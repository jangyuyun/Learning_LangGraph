"""
Demo 01 — The core of LangGraph: State, Nodes, Edges.  (No LLM, no token needed.)

    START → shout → count ─┬─(long)──→ trim ─→ END
                           └─(short)─────────→ END

Concepts:
  • State      : a TypedDict shared by every node.
  • Node       : a function(state) -> dict with *only the keys it updates*.
  • Reducer    : `Annotated[list, operator.add]` means "append" instead of "overwrite".
  • Edge       : fixed transition between nodes.
  • Conditional edge : a function that looks at state and picks the next node.

Run:  uv run demos/01_hello_graph.py "hello langgraph, this is a long sentence"
"""

import operator
import sys
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


# 1) State --------------------------------------------------------------------
class State(TypedDict):
    text: str                                   # overwritten by each update
    log: Annotated[list[str], operator.add]     # appended to by each update


# 2) Nodes --------------------------------------------------------------------
def shout(state: State) -> dict:
    return {"text": state["text"].upper(), "log": ["shout: uppercased"]}


def count(state: State) -> dict:
    return {"log": [f"count: {len(state['text'])} chars"]}


def trim(state: State) -> dict:
    return {"text": state["text"][:20] + "…", "log": ["trim: cut to 20 chars"]}


# 3) Router for the conditional edge -----------------------------------------
def is_long(state: State) -> Literal["trim", "__end__"]:
    return "trim" if len(state["text"]) > 20 else END


# 4) Wire it up ---------------------------------------------------------------
builder = StateGraph(State)
builder.add_node("shout", shout)
builder.add_node("count", count)
builder.add_node("trim", trim)

builder.add_edge(START, "shout")
builder.add_edge("shout", "count")
builder.add_conditional_edges("count", is_long)
builder.add_edge("trim", END)

graph = builder.compile()


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "hello langgraph, nice to meet you"

    print("Graph (Mermaid — paste into https://mermaid.live):")
    print(graph.get_graph().draw_mermaid())

    print("── stream(stream_mode='updates'): what each node returned ──")
    for update in graph.stream({"text": text, "log": []}, stream_mode="updates"):
        print(update)

    print("\n── invoke(): the final state ──")
    print(graph.invoke({"text": text, "log": []}))
