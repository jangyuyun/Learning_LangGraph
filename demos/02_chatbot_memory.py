"""
Demo 02 — A chatbot with memory (checkpointer + thread_id).

    START → chat → END        (one turn per invoke; memory lives in the checkpointer)

Concepts:
  • MessagesState : built-in state with `messages` + the `add_messages` reducer.
  • Async nodes   : nodes can be `async def`; run the graph with `ainvoke`.
  • Checkpointer  : InMemorySaver stores state after every step, keyed by thread_id.
                    Same thread_id → conversation continues. New thread_id → fresh chat.
  • aget_state    : inspect what's saved for a thread.

Run:  uv run demos/02_chatbot_memory.py
      Commands: /new (new thread), /switch [id|#] (switch or list threads),
                /history (show saved state), /quit
"""

import asyncio
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from llm import ask_llm


def to_transcript(messages) -> str:
    lines = []
    for m in messages:
        who = "User" if m.type == "human" else "Assistant"
        lines.append(f"{who}: {m.content}")
    return "\n\n".join(lines)


async def chat(state: MessagesState) -> dict:
    # LangGraph state supplies the whole conversation history.
    prompt = (
        "Continue this conversation. Reply only as the Assistant to the last User message.\n\n"
        f"<conversation>\n{to_transcript(state['messages'])}\n</conversation>"
    )
    reply = await ask_llm(prompt, system="You are a friendly, concise assistant.")
    return {"messages": [AIMessage(reply)]}  # add_messages appends this


builder = StateGraph(MessagesState)
builder.add_node("chat", chat)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)
graph = builder.compile(checkpointer=InMemorySaver())


async def switch_thread(target: str, current_thread_id: str, threads: list[str]) -> str:
    """Switch to another thread by ID, unique prefix, or 1-based list index."""
    if not target:
        print("Threads:")
        for idx, tid in enumerate(threads, 1):
            marker = "*" if tid == current_thread_id else " "
            snapshot = await graph.aget_state({"configurable": {"thread_id": tid}})
            count = len(snapshot.values.get("messages", []))
            print(f"  {marker} {idx}. {tid} ({count} messages)")
        print("Usage: /switch <thread_id | #>\n")
        return current_thread_id

    if target.isdigit():
        idx = int(target) - 1
        if 0 <= idx < len(threads):
            new_thread_id = threads[idx]
        else:
            print(f"— invalid thread index {target} (1..{len(threads)}) —\n")
            return current_thread_id
    else:
        matches = [tid for tid in threads if tid == target or tid.startswith(target)]
        if len(matches) == 1:
            new_thread_id = matches[0]
        elif len(matches) > 1:
            print(f"— ambiguous prefix '{target}': {', '.join(matches)} —\n")
            return current_thread_id
        else:
            new_thread_id = target
            threads.append(new_thread_id)

    snapshot = await graph.aget_state({"configurable": {"thread_id": new_thread_id}})
    count = len(snapshot.values.get("messages", []))
    print(f"— switched to thread {new_thread_id} ({count} saved messages) —\n")
    return new_thread_id


async def main():
    thread_id = str(uuid.uuid4())[:8]
    threads = [thread_id]
    print(f"Chat started (thread {thread_id}). Try telling it your name, then /new, then /switch.\n")

    while True:
        user = input("you> ").strip()
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/new":
            thread_id = str(uuid.uuid4())[:8]
            threads.append(thread_id)
            print(f"— new thread {thread_id}: memory is empty —\n")
            continue
        if user == "/switch" or user.startswith("/switch "):
            target = user[len("/switch"):].strip()
            thread_id = await switch_thread(target, thread_id, threads)
            continue

        config = {"configurable": {"thread_id": thread_id}}

        if user == "/history":
            snapshot = await graph.aget_state(config)
            for m in snapshot.values.get("messages", []):
                print(f"  [{m.type}] {m.content[:80]}")
            print()
            continue

        # Only send the NEW message — the checkpointer supplies the rest.
        result = await graph.ainvoke({"messages": [HumanMessage(user)]}, config)
        print(f"assistant> {result['messages'][-1].content}\n")


if __name__ == "__main__":
    asyncio.run(main())
