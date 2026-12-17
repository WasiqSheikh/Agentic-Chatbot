"""Streamlit UI for the LangGraph chatbot backend (with streaming)."""

import uuid

from langchain_core.messages import AIMessage, HumanMessage
import streamlit as st

from app_chatbot_backend import chatbot

st.set_page_config(
    page_title="Agentic Chatbot",
    page_icon="🤖",
    layout="centered",
)

st.title("🤖 Agentic Chatbot")
st.caption("LangGraph + Groq · streaming replies · memory via thread_id")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "streamlit-1"

if "message_history" not in st.session_state:
    st.session_state.message_history = []

with st.sidebar:
    st.subheader("Session")
    st.text(f"Thread: {st.session_state.thread_id}")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.message_history = []
        st.session_state.thread_id = f"streamlit-{uuid.uuid4().hex[:8]}"
        st.rerun()

# load conversation history
for message in st.session_state.message_history:
    with st.chat_message(message["role"]):
        st.text(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    st.session_state.message_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.chat_message("assistant"):
        def token_stream():
            for message_chunk, _metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
                stream_mode="messages",
            ):
                if isinstance(message_chunk, AIMessage) and message_chunk.content:
                    content = message_chunk.content
                    if isinstance(content, str):
                        yield content
                    elif isinstance(content, list):
                        for block in content:
                            if isinstance(block, str):
                                yield block
                            elif isinstance(block, dict) and block.get("text"):
                                yield str(block["text"])

        ai_message = st.write_stream(token_stream())

    st.session_state.message_history.append(
        {"role": "assistant", "content": ai_message or ""}
    )
