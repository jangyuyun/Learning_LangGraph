"""
Demo 03 — Routing: let the model classify, let the graph branch.

                      ┌─→ math_expert ──┐
    START → classify ─┼─→ code_expert ──┼─→ END
                      └─→ general_expert┘

Concepts:
  • An LLM node that produces *structured* output (JSON) that's stored in state.
  • add_conditional_edges with a path map: router return value → node name.
  • One node function reused for several nodes (via a small factory).

Run:  uv run demos/03_router.py
      uv run demos/03_router.py "What is the derivative of x^3?"
"""

import asyncio
import sys
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from llm import ask_llm, ask_llm_json


class State(TypedDict):
    question: str
    category: str
    answer: str


async def classify(state: State) -> dict:
    result = await ask_llm_json(
        "Classify this question into exactly one category: math, code, or general.\n"
        f"Question: {state['question']}\n"
        'Format: {"category": "math" | "code" | "general"}'
    )
    category = result.get("category", "general")
    print(f"  [classify] → {category}")
    return {"category": category}


def make_expert(persona: str):
    async def expert(state: State) -> dict:
        answer = await ask_llm(state["question"], system=persona + " Answer in 3 sentences or fewer.")
        return {"answer": answer}
    return expert


def route(state: State) -> str:
    return state["category"]


builder = StateGraph(State)
builder.add_node("classify", classify)
builder.add_node("math_expert", make_expert("You are a patient math tutor who shows the key step."))
builder.add_node("code_expert", make_expert("You are a senior Python engineer; include a tiny code snippet."))
builder.add_node("general_expert", make_expert("You are a knowledgeable generalist."))

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route,
    {"math": "math_expert", "code": "code_expert", "general": "general_expert"},
)
for node in ("math_expert", "code_expert", "general_expert"):
    builder.add_edge(node, END)

graph = builder.compile()


async def main():
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else [
        "What is 17% of 240?",
        "How do I reverse a list in Python?",
        "Why is the sky blue?",
    ]
    for q in questions:
        print(f"\nQ: {q}")
        result = await graph.ainvoke({"question": q})
        print(f"A ({result['category']}): {result['answer']}")


if __name__ == "__main__":
    asyncio.run(main())
