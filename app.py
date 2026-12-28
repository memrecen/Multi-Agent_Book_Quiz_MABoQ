import json
from pathlib import Path

import streamlit as st

import config
from agents.interviewer import ask_question
from graph import build_graph
from llm import LLMConnectionError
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
            f"External live quiz is blocked by default (`ALLOW_CLOUD_QUIZ=false`). "
            f"Active external egress: {reasons_text}, which would send a child's answers "
            "and session state outside this device.\n\n"
            "- Recommended: keep live quizzes local (`LLM_PRESET=` empty / `local`), "
            "disable `LANGSMITH_TRACING` / `LANGCHAIN_TRACING_V2`, and use "
            "`LLM_PREPARE_PRESET` only for offline book preparation.\n"
            "- To explicitly allow cloud/traced live quizzes, set `ALLOW_CLOUD_QUIZ=true` "
            "in your environment or `.env`."
        )
        st.stop()
    st.warning(
        f"Privacy notice: External data egress is active ({reasons_text}). "
        "The child's answers and session transcript may be sent to external services."
    )
else:
    st.caption(f"Active LLM: local Ollama (`{config.MODEL}`) — tracing off, data stays on this device.")

books = sorted(p.stem for p in Path("data/questions").glob("*.json"))
if not books:
    st.warning("No question files found in `data/questions/`. Prepare a book first.")
    st.stop()

slug = st.selectbox("Book", books)
save_locally = st.checkbox("Save completed session locally (`data/sessions/`)", value=True)

if st.button("Start session"):
    questions = json.loads(Path(f"data/questions/{slug}.json").read_text(encoding="utf-8"))
    if not questions:
        st.error(f"Question file `{slug}.json` is empty.")
        st.stop()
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
    st.session_state.saved_session_record = None
    st.session_state.saved_session_path = ""
    st.session_state.save_error = ""

if "state" in st.session_state:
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
        active_slug = st.session_state.get("book_slug", slug)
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
