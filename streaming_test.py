from app_chatbot_backend import chatbot
from langchain_core.messages import AIMessage, HumanMessage

thread_id = "1"
config = {"configurable": {"thread_id": thread_id}}
message = HumanMessage(content="Write a short paragraph about LangGraph")

# stream_mode="messages" yields (message_chunk, metadata) tuples
for message_chunk, metadata in chatbot.stream(
    {"messages": [message]},
    config=config,
    stream_mode="messages",
):
    if isinstance(message_chunk, AIMessage) and message_chunk.content:
        content = message_chunk.content
        if isinstance(content, str):
            print(content, end="", flush=True)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, str):
                    print(block, end="", flush=True)
                elif isinstance(block, dict) and block.get("text"):
                    print(block["text"], end="", flush=True)

print()
