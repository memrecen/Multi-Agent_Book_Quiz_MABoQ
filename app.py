import json
import os
from pathlib import Path

import streamlit as st

import config
from agents.interviewer import ask_question
from book_io import extract_text_from_bytes
from graph import FINISH_THANK_YOU_MSG, build_graph, route
from llm import LLMConnectionError
from pdf_report import build_parent_report_pdf
from prepare_book import derive_title, prepare_book
from scoring import compute_parent_percentages, compute_score_rings, summarize
from session_store import (
    build_session_record,
    external_egress_reasons,
    is_cloud_provider,
    is_cloud_quiz_blocked,
    is_tracing_enabled,
    save_session_record,
)
from ui_preview import (
    PREVIEW_SCENARIOS,
    build_preview_payload,
    list_saved_session_files,
    load_saved_session_preview,
)
from ui_theme import (
    build_hero_html,
    build_parent_rings_dashboard_html,
    build_quiz_progress_html,
    build_report_dashboard_html,
    build_ring_animation_css,
    build_sidebar_brand_html,
    build_theme_css,
    build_welcome_empty_state_html,
    list_ready_books,
    render_chat_bubble_html,
    render_thinking_bubble_html,
    resolve_book_title,
    slugify_filename,
)

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _is_preview_enabled() -> bool:
    """?preview=1 query parametresi veya MABQ_UI_PREVIEW=1 ortam değişkeni açık mı?"""
    qp = st.query_params.get("preview", "")
    if isinstance(qp, list):
        qp = qp[0] if qp else ""
    if str(qp).strip().lower() in _TRUTHY:
        return True
    return os.getenv("MABQ_UI_PREVIEW", "").strip().lower() in _TRUTHY


def _start_quiz_session(
    slug: str,
    questions: list[dict],
    *,
    book_title: str = "",
    notice: str = "",
) -> None:
    """Seçilen veya yeni hazırlanan soru setiyle quiz oturumunu başlat."""
    first = ask_question(questions[0])
    resolved_title = book_title.strip() or resolve_book_title(slug)
    st.session_state.state = {
        "questions": questions, "idx": 0, "followups_used": 0,
        "current_answers": [], "child_answer": "", "last_eval": {},
        "history": [], "bot_message": first, "done": False, "report": "",
    }
    st.session_state.book_slug = slug
    st.session_state.book_title = resolved_title
    st.session_state.chat = [("assistant", first)]
    st.session_state.graph = build_graph()
    st.session_state.last_warning = ""
    st.session_state.prep_notice = notice
    st.session_state.failed_draft_answer = ""
    st.session_state.saved_session_record = None
    st.session_state.saved_session_path = ""
    st.session_state.save_error = ""


def _map_progress(stage: str, frac: float) -> float:
    """Analyzer (0.00-0.55) ve Planner (0.55-1.00) ilerlemesini tek çubuğa eşle."""
    clamped = max(0.0, min(1.0, float(frac)))
    if stage == "cache":
        return 1.0
    if stage == "analyzer":
        return 0.55 * clamped
    if stage == "planner":
        return 0.55 + 0.45 * clamped
    return clamped


def _render_report_view(
    state: dict,
    summary: dict,
    record: dict,
    *,
    book_slug: str,
    book_title: str,
    is_preview: bool = False,
    saved_locally: bool = False,
    save_error: str = "",
) -> None:
    """Üstte çocuk dostu 5'li daire pano, altta animasyonlu 1+5 ebeveyn raporu ve PDF indirme."""
    history = state.get("history") or []
    rings = compute_score_rings(history)
    st.html(build_report_dashboard_html(rings, book_title=book_title))

    failed_n = rings.get("failed_count", 0)
    if failed_n:
        st.info(
            f"{failed_n} answer(s) could not be automatically scored due to a temporary "
            "model/connection issue, so they were left out of the circles above."
        )

    with st.expander("For teachers and parents", expanded=False):
        if is_preview:
            st.caption("Preview mode — sample data only; nothing was saved to disk.")
        elif saved_locally:
            st.caption("Session saved locally.")
        elif save_error:
            st.warning(save_error)

        parent_metrics = compute_parent_percentages(history)
        st.html(build_parent_rings_dashboard_html(parent_metrics))

        report_text = state.get("report") or "_No written report available._"
        st.markdown(report_text)

        dl_prefix = slugify_filename(book_title, fallback=book_slug or "session")
        sid = record.get("session_id", "report")
        key_suffix = "preview" if is_preview else f"live_{sid}"
        pdf_bytes = build_parent_report_pdf(
            book_title=book_title,
            parent_metrics=parent_metrics,
            report_text=state.get("report") or "",
            saved_at=str(record.get("saved_at") or ""),
            session_id=str(sid),
        )
        st.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name=f"{dl_prefix}_{sid}.pdf",
            mime="application/pdf",
            type="primary",
            key=f"dl_pdf_{key_suffix}",
        )


def _submit_child_answer(state: dict, answer: str) -> None:
    """Çocuğun cevabını anında ekrana çiz, son soruda teşekkür + rapor hazırlama geçişiyle akışı çalıştır."""
    st.html(render_chat_bubble_html("user", answer))
    thinking_slot = st.empty()
    thinking_slot.html(render_thinking_bubble_html())

    state_copy = dict(state, child_answer=answer)
    merged = dict(state_copy)
    try:
        for chunk in st.session_state.graph.stream(state_copy, stream_mode="updates"):
            if not isinstance(chunk, dict):
                continue
            for node_name, node_update in chunk.items():
                if isinstance(node_update, dict):
                    merged.update(node_update)
                if node_name == "evaluate" and route(merged) == "finish":
                    # Son soru bitti: rapor hazırlanırken sohbet girişini gizle, teşekkür ve bekleme balonu göster
                    thinking_slot.empty()
                    st.html(
                        "<style>[data-testid='stBottomBlockContainer']{display:none !important;}</style>"
                    )
                    st.html(render_chat_bubble_html("assistant", FINISH_THANK_YOU_MSG))
                    thinking_slot = st.empty()
                    thinking_slot.html(
                        render_thinking_bubble_html("Preparing your reading report...")
                    )
        new_state = merged
    except LLMConnectionError:
        thinking_slot.empty()
        st.session_state.failed_draft_answer = answer
        if config.LLM_PROVIDER == "ollama":
            st.error(
                "Could not reach the local Ollama service. "
                "Your answer was kept below — make sure Ollama is running and click Retry."
            )
        else:
            st.error(
                "Could not reach the LLM API service. "
                "Your answer was kept below — check your API settings/connection and click Retry."
            )
    except Exception as err:
        thinking_slot.empty()
        st.session_state.failed_draft_answer = answer
        st.error(f"An unexpected error occurred while processing your answer: {err}")
    else:
        thinking_slot.empty()
        st.session_state.failed_draft_answer = ""
        st.session_state.chat.append(("user", answer))
        st.session_state.state = new_state
        st.session_state.chat.append(("assistant", new_state["bot_message"]))
        if new_state.get("last_eval", {}).get("eval_failed"):
            if config.LLM_PROVIDER == "ollama":
                st.session_state.last_warning = (
                    "Automatic scoring failed for the last answer (Ollama unreachable or "
                    "invalid model output). Continuing safely with a fallback score."
                )
            else:
                st.session_state.last_warning = (
                    "Automatic scoring failed for the last answer (LLM API unreachable or "
                    "invalid model output). Continuing safely with a fallback score."
                )
        else:
            st.session_state.last_warning = ""
        st.rerun()


st.set_page_config(page_title="Book Buddy", page_icon="🦉", layout="wide")
st.html(build_theme_css())
st.markdown(build_ring_animation_css(), unsafe_allow_html=True)
st.html(build_hero_html())

# Gizlilik kilidi sidebar ve tüm quiz/upload kontrollerinden önce çalışır
egress_reasons = external_egress_reasons()
if egress_reasons:
    reasons_text = " and ".join(egress_reasons)
    provider_label = (
        f"`{config.LLM_PROVIDER}` / `{config.MODEL}`"
        if is_cloud_provider()
        else f"local Ollama (`{config.MODEL}`)"
    )
    tracing_note = " + tracing enabled" if is_tracing_enabled() else ""
    st.caption(f"Active LLM: {provider_label}{tracing_note} (external data egress active)")
    if is_cloud_quiz_blocked():
        st.error(
            f"External live quiz and in-app book uploads are blocked by default (`ALLOW_CLOUD_QUIZ=false`). "
            f"Active external egress: {reasons_text}, which would send uploaded book content, "
            "a child's answers, and session state outside this device.\n\n"
            "- Recommended: keep `app.py` local (`LLM_PRESET=` empty / `local`), "
            "disable `LANGSMITH_TRACING` / `LANGCHAIN_TRACING_V2`, and use "
            "`LLM_PREPARE_PRESET` only for offline CLI book preparation (`prepare_book.py`).\n"
            "- To explicitly allow cloud/traced sessions in `app.py`, set `ALLOW_CLOUD_QUIZ=true` "
            "in your environment or `.env`."
        )
        st.stop()
    st.warning(
        f"Privacy notice: External data egress is active ({reasons_text}). "
        "Uploaded book content, the child's answers, and session transcripts may be sent to external services."
    )
else:
    st.caption(f"Active LLM: local Ollama (`{config.MODEL}`) — tracing off, data stays on this device.")

preview_active = _is_preview_enabled()
chosen_preview_key = "report_mixed"
saved_files: list[dict[str, str]] = []

# Sol Sidebar: Kitap seçimi, kitap yükleme, yerel kayıt ve aktifse önizleme seçicisi
with st.sidebar:
    st.html(build_sidebar_brand_html())

    if preview_active:
        saved_files = list_saved_session_files()
        scenario_keys = list(PREVIEW_SCENARIOS.keys()) + [
            f"saved::{i}" for i in range(len(saved_files))
        ]
        scenario_labels = dict(PREVIEW_SCENARIOS)
        for idx_sf, sf in enumerate(saved_files):
            scenario_labels[f"saved::{idx_sf}"] = sf["label"]

        chosen_preview_key = st.selectbox(
            "Preview scenario",
            options=scenario_keys,
            format_func=lambda k: scenario_labels[k],
            index=scenario_keys.index("report_mixed"),
            key="mabq_preview_scenario",
        )
        if st.button("Exit preview", key="mabq_exit_preview", use_container_width=True):
            if "preview" in st.query_params:
                del st.query_params["preview"]
            st.rerun()
        st.divider()

    tab_ready, tab_upload = st.tabs(["Ready Books", "Upload"])

    with tab_ready:
        ready_books = list_ready_books()
        if not ready_books:
            st.info("No prepared books yet. Upload a TXT or PDF in the Upload tab.")
        else:
            slug_options = [b["slug"] for b in ready_books]
            slug_to_book = {b["slug"]: b for b in ready_books}

            # Yeni eklenen kitap seçili kalsın; eski/silinmiş slug varsa ilk kitaba dön
            if st.session_state.get("ready_book_selector") not in slug_to_book:
                st.session_state["ready_book_selector"] = slug_options[0]

            selected_slug = st.selectbox(
                "Choose a book",
                options=slug_options,
                format_func=lambda s: slug_to_book[s]["display_name"],
                key="ready_book_selector",
            )
            if st.button(
                "Start session",
                type="primary",
                disabled=preview_active,
                use_container_width=True,
            ):
                selected_book = slug_to_book[selected_slug]
                title = selected_book["title"]
                questions = json.loads(
                    Path(f"data/questions/{selected_slug}.json").read_text(encoding="utf-8")
                )
                if not questions:
                    st.error(f'The question set for "{title}" is empty.')
                else:
                    _start_quiz_session(selected_slug, questions, book_title=title)
                    st.rerun()

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload a TXT or PDF book",
            type=["txt", "pdf"],
            help="Scanned/image-only PDFs are not supported (no OCR). Identical files are reused automatically.",
            disabled=preview_active,
        )
        if uploaded is not None and not preview_active:
            default_title = derive_title(uploaded.name)
            book_title = st.text_input("Book title (optional)", value=default_title)
            if st.button(
                "Prepare & Start Quiz",
                type="primary",
                use_container_width=True,
            ):
                try:
                    extracted_text = extract_text_from_bytes(uploaded.name, uploaded.getvalue())
                except (ValueError, RuntimeError) as err:
                    st.error(str(err))
                else:
                    wait_notice = st.empty()
                    wait_notice.info(
                        "Preparing your book... Please keep this tab open until it finishes."
                    )
                    progress_bar = st.progress(0.0)
                    status_box = st.status("Preparing book...", expanded=True)
                    status_text = status_box.empty()

                    def _on_progress(stage: str, frac: float, msg: str) -> None:
                        overall = _map_progress(stage, frac)
                        progress_bar.progress(overall)
                        status_text.write(msg)

                    resolved_title = book_title.strip() or default_title
                    try:
                        result = prepare_book(
                            text=extracted_text,
                            source_name=uploaded.name,
                            title=resolved_title,
                            reuse_if_same_hash=True,
                            progress_callback=_on_progress,
                        )
                    except LLMConnectionError:
                        wait_notice.empty()
                        status_box.update(label="Preparation interrupted", state="error")
                        if config.LLM_PROVIDER == "ollama":
                            st.error(
                                "Could not reach local Ollama during book preparation. "
                                "Make sure Ollama is running and upload the same file again to resume."
                            )
                        else:
                            st.error(
                                "Could not reach the LLM API during book preparation. "
                                "Check your API settings and upload the same file again to resume."
                            )
                    except ValueError as err:
                        wait_notice.empty()
                        status_box.update(label="Preparation failed", state="error")
                        st.error(str(err))
                    except Exception as err:
                        wait_notice.empty()
                        status_box.update(label="Preparation failed", state="error")
                        st.error(f"An unexpected error occurred while preparing the book: {err}")
                    else:
                        wait_notice.empty()
                        questions = result.get("questions") or []
                        if not questions:
                            status_box.update(label="No questions generated", state="error")
                            st.error(
                                "No verified quiz questions could be generated from this book. "
                                "Please try a longer or clearer text."
                            )
                        else:
                            progress_bar.progress(1.0)
                            status_box.update(label="Book ready!", state="complete")
                            notice_parts: list[str] = []
                            if result.get("status") == "reused_full":
                                notice_parts.append(
                                    "This book was already prepared earlier; loaded existing questions without re-analyzing."
                                )
                            if len(questions) < config.NUM_QUESTIONS:
                                notice_parts.append(
                                    f"Generated {len(questions)} of {config.NUM_QUESTIONS} target questions. "
                                    f"Continuing the quiz with {len(questions)} question(s)."
                                )
                            # Ready Books seçicisinde yeni eklenen kitap otomatik seçili gelsin
                            st.session_state["ready_book_selector"] = result["slug"]
                            _start_quiz_session(
                                result["slug"],
                                questions,
                                book_title=resolved_title,
                                notice=" ".join(notice_parts),
                            )
                            st.rerun()

    quiz_in_progress = (
        "state" in st.session_state
        and not bool(st.session_state.state.get("done"))
    )
    save_toggle_disabled = preview_active or quiz_in_progress
    save_toggle_help = (
        "Locked during an active quiz or preview. Saves completed sessions as JSON files in data/sessions/."
        if save_toggle_disabled
        else "Saves completed sessions as JSON files in data/sessions/."
    )
    save_locally = st.toggle(
        "Save session locally",
        value=True,
        key="save_session_locally",
        disabled=save_toggle_disabled,
        help=save_toggle_help,
    )

# Önizleme modu (?preview=1): Canlı oturum state'ine dokunmadan tüm yeni ekranları göster
if preview_active:
    has_live_session = "state" in st.session_state
    live_note = (
        " Your active quiz session is preserved safely in the background and will not be overwritten."
        if has_live_session
        else ""
    )
    st.html(
        '<div class="mabq-preview-bar">'
        "<strong>UI Preview Mode (No LLM)</strong> — Inspecting sample screens without running any model."
        f"{live_note}"
        "</div>"
    )

    if chosen_preview_key.startswith("saved::"):
        sf_idx = int(chosen_preview_key.split("::", 1)[1])
        payload = load_saved_session_preview(saved_files[sf_idx]["path"])
    else:
        payload = build_preview_payload(chosen_preview_key)

    if payload["mode"] == "home":
        st.html(build_welcome_empty_state_html())
    elif payload["mode"] == "quiz":
        p_state = payload["state"]
        st.html(
            build_quiz_progress_html(
                p_state["idx"], len(p_state["questions"]), payload["book_title"]
            )
        )
        for role, msg in payload["chat"]:
            st.html(render_chat_bubble_html(role, msg))
        if payload.get("show_thinking"):
            st.html(render_thinking_bubble_html())
        st.chat_input("Preview mode — live answers are disabled here", disabled=True)
    elif payload["mode"] == "report":
        _render_report_view(
            payload["state"],
            payload["summary"],
            payload["record"],
            book_slug=payload["book_slug"],
            book_title=payload["book_title"],
            is_preview=True,
        )
    st.stop()

# Canlı oturum ana alanı
if "state" not in st.session_state:
    st.html(build_welcome_empty_state_html())
else:
    if st.session_state.get("prep_notice"):
        st.info(st.session_state.prep_notice)

    state = st.session_state.state
    active_slug = st.session_state.get("book_slug", "")
    active_title = st.session_state.get("book_title") or resolve_book_title(active_slug)

    if not state["done"]:
        st.html(
            build_quiz_progress_html(
                state["idx"], len(state["questions"]), active_title
            )
        )
        for role, msg in st.session_state.chat:
            st.html(render_chat_bubble_html(role, msg))

        if st.session_state.get("last_warning"):
            st.warning(st.session_state.last_warning)

        pending_retry = st.session_state.get("failed_draft_answer", "")
        retry_clicked = False
        if pending_retry:
            st.info(f'Saved unsent answer: "{pending_retry}"')
            retry_clicked = st.button("Retry last answer", type="primary")

        answer = st.chat_input("Type your answer...")
        to_send = pending_retry if retry_clicked else answer
        if to_send:
            _submit_child_answer(state, to_send)
    else:
        if st.session_state.get("last_warning"):
            st.warning(st.session_state.last_warning)

        summary = summarize(state["history"])
        if st.session_state.get("saved_session_record") is None:
            record = build_session_record(active_slug, state, summary)
            st.session_state.saved_session_record = record
            if save_locally:
                try:
                    saved_path = save_session_record(record)
                    st.session_state.saved_session_path = str(saved_path)
                except OSError as err:
                    st.session_state.save_error = f"Could not save session locally: {err}"

        record = st.session_state.saved_session_record
        _render_report_view(
            state,
            summary,
            record,
            book_slug=active_slug,
            book_title=active_title,
            is_preview=False,
            saved_locally=bool(st.session_state.get("saved_session_path")),
            save_error=st.session_state.get("save_error", ""),
        )

        if st.session_state.get("chat"):
            with st.expander("Conversation history", expanded=False):
                for role, msg in st.session_state.chat:
                    st.html(render_chat_bubble_html(role, msg))
