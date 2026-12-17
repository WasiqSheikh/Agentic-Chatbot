"""Streamlit UI for the LangGraph chatbot backend."""

import uuid

from langchain_core.messages import HumanMessage
import streamlit as st

from app_chatbot_backend import as_text, chatbot

st.set_page_config(
    page_title="Agentic Chatbot",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 Agentic Chatbot")
st.caption("LangGraph + Groq · conversation memory via thread_id")

# One thread per Streamlit session so MemorySaver keeps chat history
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "streamlit-1"

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar controls
with st.sidebar:
    st.subheader("Session")
    st.text(f"Thread: {st.session_state.thread_id}")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        # new thread so checkpointer history also resets for the UI
        st.session_state.thread_id = f"streamlit-{uuid.uuid4().hex[:8]}"
        st.rerun()

# Render history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Enter a message"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                result = chatbot.invoke(
                    {"messages": [HumanMessage(content=prompt)]},
                    config=config,
                )
                reply = as_text(result["messages"][-1])
            except Exception as exc:  # noqa: BLE001
                reply = f"Error: {exc}"

        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
