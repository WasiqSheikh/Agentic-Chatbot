"""Streamlit chatbot UI with UUID threads + SQLite persistence."""

import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from app_chatbot_db_backend import as_text, chatbot, get_all_threads

st.set_page_config(
    page_title="Agentic Chatbot (SQLite)",
    page_icon="🤖",
    layout="centered",
)


def generate_thread_id() -> str:
    """Every new conversation gets a unique UUID."""
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    if thread_id not in st.session_state.chat_threads:
        st.session_state.chat_threads.append(thread_id)


def reset_chat() -> None:
    st.session_state.thread_id = generate_thread_id()
    st.session_state.message_history = []
    add_thread(st.session_state.thread_id)


def load_conversation(thread_id: str) -> list[dict]:
    """Read SQLite checkpoints for this UUID and convert for the UI."""
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", [])

    ui_messages: list[dict] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            continue
        ui_messages.append({"role": role, "content": as_text(message)})
    return ui_messages


# First load: restore thread list from chatbot.db (survives refresh/restart)
if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = get_all_threads()

if "thread_id" not in st.session_state:
    if st.session_state.chat_threads:
        st.session_state.thread_id = st.session_state.chat_threads[0]
    else:
        st.session_state.thread_id = generate_thread_id()

if "message_history" not in st.session_state:
    st.session_state.message_history = load_conversation(st.session_state.thread_id)

add_thread(st.session_state.thread_id)

with st.sidebar:
    st.title("My Conversations")
    if st.button("New Chat", use_container_width=True):
        reset_chat()
        st.rerun()

    st.caption("Active thread")
    st.code(st.session_state.thread_id, language=None)

    for thread_id in reversed(st.session_state.chat_threads):
        label = f"Chat · {thread_id[:8]}"
        if st.button(label, key=thread_id, use_container_width=True):
            st.session_state.thread_id = thread_id
            st.session_state.message_history = load_conversation(thread_id)
            st.rerun()

st.title("🤖 Agentic Chatbot")
st.caption("LangGraph + Groq · SQLite · one UUID per chat")

for message in st.session_state.message_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    st.session_state.message_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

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
    # Keep DB thread list in sync after first message of a new chat
    for saved_id in get_all_threads():
        add_thread(saved_id)
