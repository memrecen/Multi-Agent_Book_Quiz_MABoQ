import json
from pathlib import Path

import streamlit as st

import config
from agents.interviewer import ask_question
from graph import build_graph
from llm import LLMConnectionError
from scoring import summarize

st.title("📚 Book Buddy")

books = sorted(p.stem for p in Path("data/questions").glob("*.json"))
if not books:
    st.warning("No question files found in `data/questions/`. Prepare a book first.")
    st.stop()

slug = st.selectbox("Book", books)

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
    st.session_state.chat = [("assistant", first)]
    st.session_state.graph = build_graph()
    st.session_state.last_warning = ""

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
        st.success("Session finished")
        failed_n = sum(
            1 for h in state["history"] if h.get("evaluation", {}).get("eval_failed")
        )
        if failed_n:
            st.warning(
                f"{failed_n} of {len(state['history'])} answer(s) could not be "
                "automatically scored due to a local model/connection issue."
            )
        st.subheader("Report")
        st.write(state["report"])
        with st.expander("Scores (computed by code)"):
            st.json(summarize(state["history"]))
        with st.expander("Raw evaluation log"):
            st.json(state["history"])