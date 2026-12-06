"""
Demo 05 — Human-in-the-loop with interrupt() and Command(resume=...).

    START → draft → review ──(approve)──→ send → END
              ▲        │ ──(reject)───→ END
              └────────┘ (revise with feedback)

The graph PAUSES inside `review`, saves its state in the checkpointer, and
hands control back to your code. You show the draft to a human, then resume
the graph with their decision.

Concepts:
  • interrupt(value)     : pause the graph, surface `value` to the caller.
  • Command(resume=x)    : resume; `interrupt(...)` returns x inside the node.
  • Command(goto=..., update=...) : a node can choose the next node itself
                                    (no conditional edge needed).
  • A checkpointer is REQUIRED for interrupts (that's where the pause lives).
  • Gotcha: on resume the interrupted node re-runs from its first line, so
    don't put side effects before interrupt().

Run:  uv run demos/05_human_in_the_loop.py
"""

import asyncio
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from llm import ask_llm


class State(TypedDict):
    request: str
    draft: str
    feedback: str
    revisions: int


async def draft(state: State) -> dict:
    prompt = f"Write a short, polite email (under 120 words) for this request:\n{state['request']}"
    if state.get("feedback"):
        prompt += f"\n\nPrevious draft:\n{state['draft']}\n\nRevise it using this feedback:\n{state['feedback']}"
    text = await ask_llm(prompt, system="You write clear, warm, professional emails. Output only the email.")
    return {"draft": text, "revisions": state.get("revisions", 0) + 1}


def review(state: State) -> Command[Literal["send", "draft", "__end__"]]:
    decision = interrupt({"draft": state["draft"], "revision": state["revisions"]})
    # ↑ execution stops here on the first pass; on resume, `decision` = the resume value

    if decision == "approve":
        return Command(goto="send")
    if decision == "reject":
        return Command(goto=END)
    return Command(goto="draft", update={"feedback": decision})


def send(state: State) -> dict:
    print("\n📤 (pretend) email sent!\n")
    return {}


builder = StateGraph(State)
builder.add_node("draft", draft)
builder.add_node("review", review)
builder.add_node("send", send)
builder.add_edge(START, "draft")
builder.add_edge("draft", "review")   # review routes itself via Command
builder.add_edge("send", END)
graph = builder.compile(checkpointer=InMemorySaver())


async def main():
    config = {"configurable": {"thread_id": "email-1"}}
    request = input("What email should the assistant draft?\n> ").strip() or (
        "Ask my manager for Friday off to attend my sister's graduation."
    )

    result = await graph.ainvoke({"request": request, "feedback": "", "revisions": 0}, config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"\n──── Draft #{payload['revision']} ────\n{payload['draft']}\n" + "─" * 24)
        answer = input("Type 'approve', 'reject', or feedback for a revision:\n> ").strip()
        result = await graph.ainvoke(Command(resume=answer or "approve"), config)

    print(f"Done after {result['revisions']} draft(s).")


if __name__ == "__main__":
    asyncio.run(main())
