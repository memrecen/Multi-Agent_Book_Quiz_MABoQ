import json
from pathlib import Path

import streamlit as st

import config
from agents.interviewer import ask_question
from book_io import extract_text_from_bytes
from graph import build_graph
from llm import LLMConnectionError
from prepare_book import derive_title, prepare_book
from scoring import summarize
from session_store import (
    build_session_record,
    external_egress_reasons,
    format_session_markdown,
    is_cloud_provider,
    is_cloud_quiz_blocked,
    is_tracing_enabled,
    save_session_record,
)


def _start_quiz_session(slug: str, questions: list[dict], *, notice: str = "") -> None:
    """Seçilen veya yeni hazırlanan soru setiyle quiz oturumunu başlat."""
    first = ask_question(questions[0])
    st.session_state.state = {
        "questions": questions, "idx": 0, "followups_used": 0,
        "current_answers": [], "child_answer": "", "last_eval": {},
        "history": [], "bot_message": first, "done": False, "report": "",
    }
    st.session_state.book_slug = slug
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


st.title("📚 Book Buddy")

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

save_locally = st.checkbox("Save completed session locally (`data/sessions/`)", value=True)

tab_ready, tab_upload = st.tabs(["Ready Books", "Upload Book (TXT / PDF)"])

with tab_ready:
    books = sorted(p.stem for p in Path("data/questions").glob("*.json"))
    if not books:
        st.info("No prepared question files found in `data/questions/`. Upload a TXT or PDF book in the next tab.")
    else:
        slug = st.selectbox("Book", books)
        if st.button("Start session"):
            questions = json.loads(Path(f"data/questions/{slug}.json").read_text(encoding="utf-8"))
            if not questions:
                st.error(f"Question file `{slug}.json` is empty.")
            else:
                _start_quiz_session(slug, questions)
                st.rerun()

with tab_upload:
    uploaded = st.file_uploader(
        "Upload a TXT or text-based PDF book",
        type=["txt", "pdf"],
        help="Scanned/image-only PDFs are not supported (no OCR). Identical files are reused automatically without re-analyzing.",
    )
    if uploaded is not None:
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

                try:
                    result = prepare_book(
                        text=extracted_text,
                        source_name=uploaded.name,
                        title=(book_title.strip() or default_title),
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
                            notice=" ".join(notice_parts),
                        )
                        st.rerun()

if "state" in st.session_state:
    if st.session_state.get("prep_notice"):
        st.info(st.session_state.prep_notice)

    for role, msg in st.session_state.chat:
        st.chat_message(role).write(msg)

    if st.session_state.get("last_warning"):
        st.warning(st.session_state.last_warning)

    state = st.session_state.state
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
        active_slug = st.session_state.get("book_slug", "")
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
        st.success("Session finished")
        if st.session_state.get("saved_session_path"):
            st.caption(f"Session saved locally: `{st.session_state.saved_session_path}`")
        elif st.session_state.get("save_error"):
            st.warning(st.session_state.save_error)

        failed_n = sum(
            1 for h in state["history"] if h.get("evaluation", {}).get("eval_failed")
        )
        if failed_n:
            st.warning(
                f"{failed_n} of {len(state['history'])} answer(s) could not be "
                "automatically scored due to a model/connection issue."
            )

        st.subheader("Report")
        st.write(state["report"])

        col_json, col_md = st.columns(2)
        with col_json:
            st.download_button(
                "Download JSON",
                data=json.dumps(record, indent=2, ensure_ascii=False),
                file_name=f"{active_slug}_{record['session_id']}.json",
                mime="application/json",
            )
        with col_md:
            st.download_button(
                "Download Markdown",
                data=format_session_markdown(record),
                file_name=f"{active_slug}_{record['session_id']}.md",
                mime="text/markdown",
            )

        with st.expander("Scores (computed by code)"):
            st.json(summary)
        with st.expander("Raw evaluation log"):
            st.json(state["history"])
