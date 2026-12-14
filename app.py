import json
from pathlib import Path

import streamlit as st

from agents.interviewer import ask_question
from graph import build_graph
from scoring import summarize

st.title("📚 Book Buddy")

books = sorted(p.stem for p in Path("data/questions").glob("*.json"))
slug = st.selectbox("Book", books)

if st.button("Start session"):
    questions = json.loads(Path(f"data/questions/{slug}.json").read_text(encoding="utf-8"))
    first = ask_question(questions[0])
    st.session_state.state = {
        "questions": questions, "idx": 0, "followups_used": 0,
        "current_answers": [], "child_answer": "", "last_eval": {},
        "history": [], "bot_message": first, "done": False, "report": "",
    }
    st.session_state.chat = [("assistant", first)]
    st.session_state.graph = build_graph()

if "state" in st.session_state:
    for role, msg in st.session_state.chat:
        st.chat_message(role).write(msg)

    state = st.session_state.state
    if not state["done"]:
        answer = st.chat_input("Type your answer...")
        if answer:
            st.session_state.chat.append(("user", answer))
            state["child_answer"] = answer
            new_state = st.session_state.graph.invoke(state)
            st.session_state.state = new_state
            st.session_state.chat.append(("assistant", new_state["bot_message"]))
            st.rerun()
    else:
        st.success("Session finished")
        st.subheader("Report")
        st.write(state["report"])
        with st.expander("Scores (computed by code)"):
            st.json(summarize(state["history"]))
        with st.expander("Raw evaluation log"):
            st.json(state["history"])