from typing import Annotated, TypedDict
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()

model = ChatGroq(model="qwen/qwen3.8-27b", temperature=0, max_tokens=800)

DB_PATH = Path(__file__).resolve().parent / "chatbot.db"


def as_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                text = getattr(block, "text", None)
                if text:
                    parts.append(str(text))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState) -> dict:
    response = model.invoke(state["messages"])
    return {"messages": [response]}


graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

# check_same_thread=False: Streamlit may read/write from different threads
conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
checkpointer = SqliteSaver(conn)
chatbot = graph.compile(checkpointer=checkpointer)


def get_all_threads() -> list[str]:
    """Return unique thread UUIDs stored in chatbot.db (newest first if possible)."""
    seen: list[str] = []
    for ckpt in checkpointer.list(None):
        thread_id = ckpt.config["configurable"].get("thread_id")
        if thread_id and thread_id not in seen:
            seen.append(thread_id)
    return seen


if __name__ == "__main__":
    thread_id = "1"
    config = {"configurable": {"thread_id": thread_id}}

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        response = chatbot.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        print("AI:", as_text(response["messages"][-1]))
        print("Threads:", get_all_threads())
