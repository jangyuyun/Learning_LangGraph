"""
Demo 04 — A tool-using agent (ReAct loop) built by hand.

    START → agent ─┬─(wants a tool)─→ tools ─┐
             ▲     └─(final answer)─→ END    │
             └───────────────────────────────┘

This graph is a cycle. The model decides what to do next, and the graph
executes tools and loops back until the model gives a final answer.

Concepts:
  • Cycles in the graph (agent ↔ tools).
  • State as an "agent scratchpad" (list of steps, appended with a reducer).
  • A safety limit on iterations (also see `recursion_limit` in the config).
  • astream(stream_mode="updates") to watch the agent think step by step.

Run:  uv run demos/04_tool_agent.py
      uv run demos/04_tool_agent.py "Is it warmer in Tokyo or Paris, and by how many degrees times 3?"
"""

import ast
import asyncio
import json
import operator
import sys
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from llm import ask_llm_json

MAX_STEPS = 6


# ── Tools: plain Python functions ────────────────────────────────────────────
def calculator(expression: str) -> str:
    """Safely evaluate arithmetic like '(3 + 4) * 2 ** 3'."""
    ops = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg, ast.UAdd: operator.pos,
    }

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.operand))
        raise ValueError("unsupported expression")

    return str(ev(ast.parse(expression, mode="eval").body))


def get_weather(city: str) -> str:
    """Fetch current weather for a city using Open-Meteo (free, no API key)."""
    geo_url = (
        f"https://geocoding-api.open-meteo.com/v1/search"
        f"?name={urllib.parse.quote(city)}&count=1"
    )
    with urllib.request.urlopen(geo_url, timeout=10) as r:
        results = json.loads(r.read()).get("results")
    if not results:
        return f"No location found for {city}"

    loc = results[0]
    wx_url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={loc['latitude']}&longitude={loc['longitude']}"
        f"&current=temperature_2m,apparent_temperature,wind_speed_10m"
    )
    with urllib.request.urlopen(wx_url, timeout=10) as r:
        cur = json.loads(r.read())["current"]

    place = f"{loc['name']}, {loc['country']}" if loc.get("country") else loc["name"]
    return (
        f"{place}: {cur['temperature_2m']}°C "
        f"(feels like {cur['apparent_temperature']}°C), "
        f"wind {cur['wind_speed_10m']} km/h"
    )


def get_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


TOOLS = {
    "calculator": (calculator, '{"expression": "<arithmetic>"}'),
    "get_weather": (get_weather, '{"city": "<city name>"}'),
    "get_time": (get_time, "{}"),
}


# ── State ────────────────────────────────────────────────────────────────────
class State(TypedDict):
    question: str
    steps: Annotated[list[dict], operator.add]   # tool calls + results
    pending: dict | None                          # the tool call the model just asked for
    answer: str


# ── Nodes ────────────────────────────────────────────────────────────────────
async def agent(state: State) -> dict:
    tool_list = "\n".join(f"- {name}: input {schema}" for name, (_, schema) in TOOLS.items())
    history = "\n".join(
        f"Step {i+1}: called {s['tool']}({json.dumps(s['input'])}) → {s['result']}"
        for i, s in enumerate(state["steps"])
    ) or "(no steps yet)"

    decision = await ask_llm_json(
        f"Answer the user's question. You may use tools, one at a time.\n\n"
        f"Tools:\n{tool_list}\n\n"
        f"Question: {state['question']}\n\n"
        f"Previous steps:\n{history}\n\n"
        "Decide the next action. Either\n"
        '  {"action": "tool", "tool": "<name>", "input": {...}}\n'
        "or, when you have enough information,\n"
        '  {"action": "final", "answer": "<answer for the user>"}',
        system="You are a careful agent. Never guess numbers — use the calculator.",
    )

    if decision.get("action") == "final" or len(state["steps"]) >= MAX_STEPS:
        return {"answer": decision.get("answer", "I ran out of steps."), "pending": None}
    return {"pending": {"tool": decision["tool"], "input": decision.get("input", {})}}


def tools(state: State) -> dict:
    call = state["pending"]
    fn, _ = TOOLS.get(call["tool"], (None, None))
    try:
        result = fn(**call["input"]) if fn else f"Unknown tool {call['tool']}"
    except Exception as e:  # feed errors back to the model so it can recover
        result = f"Error: {e}"
    return {"steps": [{**call, "result": result}], "pending": None}


def should_continue(state: State) -> Literal["tools", "__end__"]:
    return "tools" if state.get("pending") else END


# ── Graph ────────────────────────────────────────────────────────────────────
builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", tools)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue)
builder.add_edge("tools", "agent")   # ← the cycle
graph = builder.compile()


async def main():
    question = " ".join(sys.argv[1:]) or (
        "What's the temperature difference between Sydney and New York, "
        "and what is that difference squared?"
    )
    print(f"Q: {question}\n")

    init = {"question": question, "steps": [], "pending": None, "answer": ""}
    async for update in graph.astream(init, stream_mode="updates", config={"recursion_limit": 25}):
        for node, data in update.items():
            if node == "agent" and data.get("pending"):
                p = data["pending"]
                print(f"🤔 agent → call {p['tool']}({json.dumps(p['input'])})")
            elif node == "tools":
                print(f"🔧 tools → {data['steps'][-1]['result']}")
            elif node == "agent":
                print(f"\n✅ {data['answer']}")


if __name__ == "__main__":
    asyncio.run(main())
