"""
Demo 06 — Parallel fan-out / fan-in with the Send API (map-reduce).

                   ┌─→ write_section(subtopic 1) ─┐
    START → plan ──┼─→ write_section(subtopic 2) ─┼─→ combine → END
                   └─→ write_section(subtopic 3) ─┘

The model's plan determines the number of parallel branches at runtime.

Concepts:
  • Send(node, payload) : launch a node with its own private input.
    Return a list of Sends from a conditional edge → they run in parallel.
  • A reducer (operator.add) merges results from all the parallel branches.
  • A node's input can use a different schema than the main graph state.

Run:  uv run demos/06_parallel_map_reduce.py "the history of coffee"
"""

import asyncio
import operator
import sys
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from llm import ask_llm, ask_llm_json


class State(TypedDict):
    topic: str
    subtopics: list[str]
    sections: Annotated[list[str], operator.add]   # parallel writers append here
    article: str


class SectionInput(TypedDict):   # private input for each parallel worker
    topic: str
    subtopic: str


async def plan(state: State) -> dict:
    result = await ask_llm_json(
        f"Plan a short article about: {state['topic']}\n"
        'Give 3 distinct subtopics. Format: {"subtopics": ["...", "...", "..."]}'
    )
    print(f"  [plan] {result['subtopics']}")
    return {"subtopics": result["subtopics"]}


def fan_out(state: State) -> list[Send]:
    return [Send("write_section", {"topic": state["topic"], "subtopic": s}) for s in state["subtopics"]]


async def write_section(inp: SectionInput) -> dict:
    t0 = time.perf_counter()
    text = await ask_llm(
        f"Write one tight paragraph (~80 words) on '{inp['subtopic']}' "
        f"as part of an article about {inp['topic']}. Start with a '### {inp['subtopic']}' heading."
    )
    print(f"  [write_section] '{inp['subtopic']}' done in {time.perf_counter() - t0:.1f}s")
    return {"sections": [text]}


async def combine(state: State) -> dict:
    intro = await ask_llm(
        f"Write a 2-sentence intro for an article about {state['topic']} "
        f"covering: {', '.join(state['subtopics'])}. Output only the intro."
    )
    return {"article": f"# {state['topic'].title()}\n\n{intro}\n\n" + "\n\n".join(state["sections"])}


builder = StateGraph(State)
builder.add_node("plan", plan)
builder.add_node("write_section", write_section)
builder.add_node("combine", combine)
builder.add_edge(START, "plan")
builder.add_conditional_edges("plan", fan_out, ["write_section"])
builder.add_edge("write_section", "combine")   # waits for ALL parallel branches
builder.add_edge("combine", END)
graph = builder.compile()


async def main():
    topic = " ".join(sys.argv[1:]) or "the history of coffee"
    t0 = time.perf_counter()
    result = await graph.ainvoke({"topic": topic, "sections": []})
    print(f"\n{result['article']}\n\n(total {time.perf_counter() - t0:.1f}s — sections ran in parallel)")


if __name__ == "__main__":
    asyncio.run(main())
