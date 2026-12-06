"""
Demo 07 — Reflection: a writer and a critic improve a result in a loop.

    START → writer → critic ─┬─(needs work & rounds left)─→ writer
                             └─(approved or out of rounds)─→ END

Concepts:
  • Two "agents" = two nodes with different system prompts, sharing state.
  • A loop with an exit condition based on BOTH LLM output and a counter.
  • Keeping a history of attempts in state for inspection.

Run:  uv run demos/07_reflection_loop.py "a haiku about debugging at 3am"
"""

import asyncio
import operator
import sys
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from llm import ask_llm, ask_llm_json

MAX_ROUNDS = 3


class State(TypedDict):
    task: str
    draft: str
    critique: str
    approved: bool
    round: int
    history: Annotated[list[str], operator.add]


async def writer(state: State) -> dict:
    prompt = f"Task: {state['task']}"
    if state.get("critique"):
        prompt += f"\n\nYour previous attempt:\n{state['draft']}\n\nCritic's feedback:\n{state['critique']}\n\nImprove it."
    draft = await ask_llm(prompt, system="You are a creative writer. Output only the piece itself.")
    n = state.get("round", 0) + 1
    print(f"\n✍️  Round {n} draft:\n{draft}")
    return {"draft": draft, "round": n, "history": [draft]}


async def critic(state: State) -> dict:
    review = await ask_llm_json(
        f"Task: {state['task']}\n\nSubmission:\n{state['draft']}\n\n"
        "Be a demanding but fair critic. Approve only if it is genuinely excellent.\n"
        'Format: {"approved": true|false, "critique": "<specific, actionable feedback>"}',
        system="You are a sharp literary critic.",
    )
    print(f"🧐 Critic: {'APPROVED' if review['approved'] else 'needs work'} — {review['critique']}")
    return {"approved": bool(review["approved"]), "critique": review["critique"]}


def next_step(state: State) -> Literal["writer", "__end__"]:
    if state["approved"] or state["round"] >= MAX_ROUNDS:
        return END
    return "writer"


builder = StateGraph(State)
builder.add_node("writer", writer)
builder.add_node("critic", critic)
builder.add_edge(START, "writer")
builder.add_edge("writer", "critic")
builder.add_conditional_edges("critic", next_step)
graph = builder.compile()


async def main():
    task = " ".join(sys.argv[1:]) or "a haiku about debugging at 3am"
    result = await graph.ainvoke({"task": task, "round": 0, "history": []})
    print(f"\n🏁 Final (after {result['round']} round(s)):\n{result['draft']}")


if __name__ == "__main__":
    asyncio.run(main())
