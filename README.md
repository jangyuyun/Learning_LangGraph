# Learning LangGraph

Hands-on LangGraph demos. LangGraph manages the **graph, state, memory and control
flow**. Choose between the Claude Agent SDK, the OpenAI Python SDK, and the
Google Antigravity Python SDK for the LLM calls.

## Setup

This is a [uv](https://docs.astral.sh/uv/) project: dependencies are listed in `pyproject.toml` and pinned in `uv.lock`.

```bash
uv sync  # creates .venv and installs everything
```

Add your provider settings to `.env` in the repo root. If you use `.evn`, the
demos read it as a fallback. Shell variables take precedence over both files.

### ChatGPT / OpenAI

Point `CHATGPT_OAUTH_TOKEN_FILE` to the ChatGPT plan CLI session file. Each
request reads the active profile's access token from that file. [Sign in with ChatGPT inference guide](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference)

```dotenv
LLM_PROVIDER=openai
CHATGPT_OAUTH_TOKEN_FILE=~/.config/chatgpt-plan-cli/sessions.json
# OPENAI_MODEL=gpt-6.2-sol
```

Relative paths are resolved from the repo root. When the session expires, run
`uv run cli.py refresh` from the ChatGPT plan CLI directory.

With the token-file setting unset, the demos use `CHATGPT_ACCESS_TOKEN` first,
then `OPENAI_API_KEY`. Set `OPENAI_MODEL` to choose a model available to your
account. [OpenAI API authentication](https://developers.openai.com/api/reference/overview/#authentication)

```bash
uv run main.py 3 "What is 17% of 240?"
```

### Claude

Claude is the default. If you switched providers, set `LLM_PROVIDER=claude` to
switch back.

```bash
# If you don't already have .env:
cp .env.example .env
claude setup-token          # needs Claude Code CLI + a Pro/Max plan
# paste the printed token into .env as CLAUDE_CODE_OAUTH_TOKEN=...
```

> If `ANTHROPIC_API_KEY` is set in your shell, it takes priority over the OAuth token.
> Run `unset ANTHROPIC_API_KEY` to use the token instead.

### Google Antigravity

Set `LLM_PROVIDER=antigravity` and provide a `GEMINI_API_KEY` (or `GOOGLE_API_KEY`):

```dotenv
LLM_PROVIDER=antigravity
GEMINI_API_KEY=your_gemini_api_key
# Optional: override the default model (defaults to gemini-4-hydrogen)
# ANTIGRAVITY_MODEL=gemini-4-hydrogen
```

To route requests through Vertex AI instead, set `GOOGLE_GENAI_USE_VERTEXAI=true`
along with either `GEMINI_API_KEY` (Express Mode) or `GOOGLE_CLOUD_PROJECT` and
`GOOGLE_CLOUD_LOCATION` using Application Default Credentials (`gcloud auth application-default login`).

## Demos (do them in order)

| # | File | What you learn |
| --- | --- | --- |
| 01 | `demos/01_hello_graph.py` | State, nodes, edges, reducers, conditional edges, streaming. **No LLM, no token needed.** |
| 02 | `demos/02_chatbot_memory.py` | `MessagesState`, async nodes, a checkpointer plus `thread_id` for memory |
| 03 | `demos/03_router.py` | The model classifies the input and the graph branches to a specialist node |
| 04 | `demos/04_tool_agent.py` | A **ReAct agent loop**: cycles, tool execution, a step limit, `astream` |
| 05 | `demos/05_human_in_the_loop.py` | `interrupt()`, `Command(resume=...)`, `Command(goto=...)` |
| 06 | `demos/06_parallel_map_reduce.py` | The `Send` API for runtime fan-out and parallel nodes, merged by a reducer |
| 07 | `demos/07_reflection_loop.py` | A writer↔critic loop with an exit condition |

```bash
uv run main.py              # list the demos
uv run main.py 1            # run demo 01 (extra args are passed through)
uv run demos/01_hello_graph.py
uv run demos/02_chatbot_memory.py
uv run demos/04_tool_agent.py "Is Tokyo warmer than Paris? By how much, times 3?"
```

## The mental model

```text
State   = a TypedDict shared by all nodes
Node    = (async) function(state) -> dict of keys to update
Reducer = how an update merges into a key (default: overwrite; operator.add: append)
Edge    = what runs next (fixed, conditional, or Send/Command chosen at runtime)
compile(checkpointer=...) = persistence → memory, interrupts, time travel
```

`demos/llm.py` selects the provider and exposes the same async text and JSON
helpers to all the LLM demos.
