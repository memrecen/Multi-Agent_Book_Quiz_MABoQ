import json
import os
from pathlib import Path

import streamlit as st

import config
from agents.interviewer import ask_question
from book_io import extract_text_from_bytes
from graph import build_graph
from llm import LLMConnectionError
from prepare_book import derive_title, prepare_book
from scoring import compute_score_rings, summarize
from session_store import (
    build_session_record,
    external_egress_reasons,
    format_session_markdown,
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
    build_quiz_progress_html,
    build_report_dashboard_html,
    build_theme_css,
    list_ready_books,
    resolve_book_title,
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
    """Çocuk dostu daire grafikli rapor ekranı ve 'For teachers and parents' açılır bölümü."""
    rings = compute_score_rings(state.get("history") or [])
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

        dl_prefix = book_slug or "session"
        sid = record.get("session_id", "report")
        key_suffix = "preview" if is_preview else f"live_{sid}"
        col_json, col_md = st.columns(2)
        with col_json:
            st.download_button(
                "Download JSON",
                data=json.dumps(record, indent=2, ensure_ascii=False),
                file_name=f"{dl_prefix}_{sid}.json",
                mime="application/json",
                key=f"dl_json_{key_suffix}",
            )
        with col_md:
            st.download_button(
                "Download Markdown",
                data=format_session_markdown(record),
                file_name=f"{dl_prefix}_{sid}.md",
                mime="text/markdown",
                key=f"dl_md_{key_suffix}",
            )

        tab_written, tab_scores, tab_raw = st.tabs(
            ["Written Report", "Scores (computed by code)", "Raw evaluation log"]
        )
        with tab_written:
            st.write(state.get("report") or "_No written report available._")
        with tab_scores:
            st.json(summary)
        with tab_raw:
            st.json(state.get("history") or [])


st.set_page_config(page_title="Book Buddy", page_icon="📚", layout="centered")
st.html(build_theme_css())
st.html(build_hero_html())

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

    saved_files = list_saved_session_files()
    scenario_keys = list(PREVIEW_SCENARIOS.keys()) + [f"saved::{i}" for i in range(len(saved_files))]
    scenario_labels = dict(PREVIEW_SCENARIOS)
    for idx_sf, sf in enumerate(saved_files):
        scenario_labels[f"saved::{idx_sf}"] = sf["label"]

    col_sel, col_exit = st.columns([4, 1])
    with col_sel:
        chosen_key = st.selectbox(
            "Preview scenario",
            options=scenario_keys,
            format_func=lambda k: scenario_labels[k],
            index=scenario_keys.index("report_mixed"),
            key="mabq_preview_scenario",
        )
    with col_exit:
        st.write("")
        if st.button("Exit preview", key="mabq_exit_preview"):
            if "preview" in st.query_params:
                del st.query_params["preview"]
            st.rerun()

    if chosen_key.startswith("saved::"):
        sf_idx = int(chosen_key.split("::", 1)[1])
        payload = load_saved_session_preview(saved_files[sf_idx]["path"])
    else:
        payload = build_preview_payload(chosen_key)

    if payload["mode"] == "quiz":
        p_state = payload["state"]
        st.html(
            build_quiz_progress_html(
                p_state["idx"], len(p_state["questions"]), payload["book_title"]
            )
        )
        for role, msg in payload["chat"]:
            st.chat_message(role).write(msg)
        st.chat_input("Preview mode — live answers are disabled here", disabled=True)
        st.stop()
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
    # payload["mode"] == "home" ise aşağıdaki Ready Books / Upload sekmelerini gösterip canlı oturumu koruyarak dur

save_locally = st.checkbox("Save completed session locally (`data/sessions/`)", value=True)

tab_ready, tab_upload = st.tabs(["Ready Books", "Upload Book (TXT / PDF)"])

with tab_ready:
    ready_books = list_ready_books()
    if not ready_books:
        st.info("No prepared books found yet. Upload a TXT or PDF book in the next tab.")
    else:
        selected_book = st.selectbox(
            "Choose a book",
            options=ready_books,
            format_func=lambda item: item["display_name"],
        )
        if st.button("Start session", type="primary", disabled=preview_active):
            slug = selected_book["slug"]
            title = selected_book["title"]
            questions = json.loads(Path(f"data/questions/{slug}.json").read_text(encoding="utf-8"))
            if not questions:
                st.error(f"The question set for \"{title}\" is empty.")
            else:
                _start_quiz_session(slug, questions, book_title=title)
                st.rerun()

with tab_upload:
    uploaded = st.file_uploader(
        "Upload a TXT or text-based PDF book",
        type=["txt", "pdf"],
        help="Scanned/image-only PDFs are not supported (no OCR). Identical files are reused automatically without re-analyzing.",
        disabled=preview_active,
    )
    if uploaded is not None and not preview_active:
        default_title = derive_title(uploaded.name)
        book_title = st.text_input("Book title (optional)", value=default_title)
        if st.button("Prepare & Start Quiz", type="primary"):
            try:
                extracted_text = extract_text_from_bytes(uploaded.name, uploaded.getvalue())
            except (ValueError, RuntimeError) as err:
                st.error(str(err))
            else:
                wait_notice = st.empty()
                wait_notice.info(
                    "Preparing your book... Please don't click anything or close this tab until it finishes."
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
                            "Could not reach the local Ollama service during book preparation. "
                            "Make sure Ollama is running and upload the same file again to resume from the saved checkpoint."
                        )
                    else:
                        st.error(
                            "Could not reach the LLM API service during book preparation. "
                            "Check your API settings/connection and upload the same file again to resume from the saved checkpoint."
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
                        _start_quiz_session(
                            result["slug"],
                            questions,
                            book_title=resolved_title,
                            notice=" ".join(notice_parts),
                        )
                        st.rerun()

if preview_active:
    st.stop()

if "state" in st.session_state:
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
        st.chat_message(role).write(msg)

    if st.session_state.get("last_warning"):
        st.warning(st.session_state.last_warning)

    if not state["done"]:
        answer = st.chat_input("Type your answer...")
        if answer:
            state_copy = dict(state, child_answer=answer)
            try:
                new_state = st.session_state.graph.invoke(state_copy)
            except LLMConnectionError:
                if config.LLM_PROVIDER == "ollama":
                    st.error(
                        "Could not reach the local Ollama service. "
                        "Please make sure Ollama is running and try submitting your answer again."
                    )
                else:
                    st.error(
                        "Could not reach the LLM API service. "
                        "Please check your API settings and connection, then try submitting your answer again."
                    )
            except Exception as err:
                st.error(f"An unexpected error occurred while processing your answer: {err}")
            else:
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
    else:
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
