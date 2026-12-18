"""Streamlit chatbot UI with tools, UUID threads, and SQLite persistence."""

import re
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app_chatbot_tool_backend import as_text, chatbot, get_all_threads


def clean_math_text(text: str) -> str:
    """Turn common LaTeX math into readable chat text."""
    if not text:
        return text

    text = text.replace(r"\(", "").replace(r"\)", "")
    text = text.replace(r"\[", "").replace(r"\]", "")
    text = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)
    replacements = {
        r"\times": "×",
        r"\div": "÷",
        r"\cdot": "·",
        r"\approx": "≈",
        r"\leq": "≤",
        r"\geq": "≥",
        r"\neq": "≠",
        r"\,": "",
        "{,}": ",",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text

st.set_page_config(
    page_title="Agentic Chatbot (Tools)",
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
            # Skip tool-call placeholders that have no visible assistant text.
            if message.tool_calls and not as_text(message):
                continue
            role = "assistant"
        else:
            continue
        ui_messages.append({"role": role, "content": clean_math_text(as_text(message))})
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
st.caption("LangGraph + Groq · Tools · SQLite · one UUID per chat")

for message in st.session_state.message_history:
    with st.chat_message(message["role"]):
        st.markdown(clean_math_text(message["content"]))

user_input = st.chat_input("Type here")

if user_input:
    st.session_state.message_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.chat_message("assistant"):
        status_holder = {"box": None}
        answer_box = st.empty()
        collected = ""

        for message_chunk, _metadata in chatbot.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
            stream_mode="messages",
        ):
            if isinstance(message_chunk, ToolMessage):
                tool_name = getattr(message_chunk, "name", "tool")
                if status_holder["box"] is None:
                    status_holder["box"] = st.status(
                        f"Using `{tool_name}` …",
                        expanded=True,
                    )
                else:
                    status_holder["box"].update(
                        label=f"Using `{tool_name}` …",
                        state="running",
                        expanded=True,
                    )

            if isinstance(message_chunk, AIMessage) and message_chunk.content:
                content = message_chunk.content
                if isinstance(content, str):
                    collected += content
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, str):
                            collected += block
                        elif isinstance(block, dict) and block.get("text"):
                            collected += str(block["text"])
                answer_box.markdown(clean_math_text(collected))

        ai_message = clean_math_text(collected)

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="Tool finished",
                state="complete",
                expanded=False,
            )

        if not ai_message:
            state = chatbot.get_state(config=config)
            saved_messages = state.values.get("messages", [])
            if saved_messages:
                ai_message = clean_math_text(as_text(saved_messages[-1]))
                if ai_message:
                    answer_box.markdown(ai_message)

    st.session_state.message_history.append(
        {"role": "assistant", "content": ai_message or ""}
    )
    for saved_id in get_all_threads():
        add_thread(saved_id)
