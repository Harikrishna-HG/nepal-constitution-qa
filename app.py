"""The web page. It talks to the service in api.py. Start it with: streamlit run app.py"""
import os

import httpx
import streamlit as st

API = os.environ.get("CONSTQA_API", "http://127.0.0.1:8000")
EXAMPLES = [
    "Can a law allow the death penalty?",
    "How soon must someone who is arrested be brought before a judge?",
    "राष्ट्रपतिको निर्वाचन कसले गर्छ?",
]


def ask(question: str) -> dict:
    try:
        r = httpx.post(f"{API}/ask", json={"question": question}, timeout=120)
    except httpx.ConnectError:
        return {"error": "The answering service is not running. Start it with: uvicorn api:app"}
    except httpx.TimeoutException:
        return {"error": "The answer took too long. Please try again."}
    if r.status_code == 422:
        return {"error": "Please ask a question of 3 to 500 characters."}
    if r.status_code != 200:
        return {"error": f"The answering service failed (code {r.status_code})."}
    return r.json()


def source(s: dict) -> None:
    with st.expander(f"{s['ref']}: {s['title']}"):
        st.text(s["text"])


def show(question: str, reply: dict) -> None:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        if "error" in reply:
            st.error(reply["error"])
            return
        st.write(reply["answer"])
        if reply["search_query"] != question:
            st.caption(f"Understood as: {reply['search_query']}")
        for w in reply["warnings"]:
            st.warning(w)
        cited = [s for s in reply["sources"] if s["cited"]]
        other = [s for s in reply["sources"] if not s["cited"]]
        for s in cited:
            source(s)
        if other:
            with st.popover("Other passages searched" if cited else "Passages searched"):
                for s in other:
                    source(s)


st.set_page_config(page_title="Constitution of Nepal Q&A", page_icon="📜")
st.title("Ask the Constitution of Nepal")
st.caption(
    "Ask in English or Nepali; answers are in English. This is a study project, not legal advice: "
    "it can be wrong, so check the Article shown under each answer."
)

history = st.session_state.setdefault("history", [])
for question, reply in history:
    show(question, reply)

question = st.chat_input("Ask a question", max_chars=500)
if not history:
    for example in EXAMPLES:
        if st.button(example):
            question = example
if question:
    with st.spinner("Searching the Constitution..."):
        history.append((question, ask(question)))
    st.rerun()
