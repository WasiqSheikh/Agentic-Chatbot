"""Streamlit chatbot UI with per-chat threads (UUID) and MemorySaver history."""

import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from app_chatbot_backend import as_text, chatbot

st.set_page_config(
    page_title="Agentic Chatbot",
    page_icon="🤖",
    layout="centered",
)


def generate_thread_id() -> str:
    """Step 1 helper: every new conversation gets a unique UUID."""
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    """Step 2 helper: keep each UUID only once in the sidebar list."""
    if thread_id not in st.session_state.chat_threads:
        st.session_state.chat_threads.append(thread_id)


def reset_chat() -> None:
    """Step 3: New Chat = new UUID + empty UI history + register the thread."""
    st.session_state.thread_id = generate_thread_id()
    st.session_state.message_history = []
    add_thread(st.session_state.thread_id)


def load_conversation(thread_id: str) -> list[dict]:
    """Step 4: read MemorySaver messages for this UUID and convert for the UI."""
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


# Step 5: session defaults on first load
if "thread_id" not in st.session_state:
    st.session_state.thread_id = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = []

if "message_history" not in st.session_state:
    st.session_state.message_history = []

add_thread(st.session_state.thread_id)

# Step 6: sidebar — New Chat + list of previous UUID threads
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
st.caption("LangGraph + Groq · MemorySaver · one UUID per chat")

# Step 7: render the currently selected thread
for message in st.session_state.message_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    st.session_state.message_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Step 8: pass the active UUID so MemorySaver stores this chat separately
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
