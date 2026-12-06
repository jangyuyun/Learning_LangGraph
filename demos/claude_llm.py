"""
Claude backend for the demos, using the Claude Agent SDK.

Auth: the Agent SDK runs the Claude Code engine, which reads
CLAUDE_CODE_OAUTH_TOKEN from the environment.
"""

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TextBlock,
    query,
)

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

token = os.getenv("CLAUDE_CODE_OAUTH_TOKEN", "")
if not token or "REPLACE_ME" in token:
    raise RuntimeError(
        "CLAUDE_CODE_OAUTH_TOKEN is missing.\n"
        "  1) cp .env.example .env\n"
        "  2) run `claude setup-token` and paste the token into .env"
    )
if os.getenv("ANTHROPIC_API_KEY"):
    print(
        "⚠️  ANTHROPIC_API_KEY is set in your environment; it takes priority over "
        "the OAuth token. Unset it if you want to use the token from .env."
    )

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")


async def ask_claude(prompt: str, system: str = "You are a helpful assistant.") -> str:
    """Send one prompt to Claude and return its text reply."""
    options = ClaudeAgentOptions(
        system_prompt=system,  # a plain string replaces Claude Code's default prompt
        model=MODEL,
        max_turns=1,           # one answer, no agentic tool loop: LangGraph is the loop
        allowed_tools=[],      # we don't want Claude Code's file/bash tools here
    )

    text_parts: list[str] = []
    final: str | None = None
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    text_parts.append(block.text)
        elif isinstance(message, ResultMessage):
            if message.is_error:
                raise RuntimeError(f"Claude call failed ({message.subtype}): {message.result}")
            final = message.result

    return (final or "".join(text_parts)).strip()


async def ask_claude_json(prompt: str, system: str = "You are a helpful assistant.") -> dict:
    """Ask Claude for a JSON object and parse it into a dict."""
    reply = await ask_claude(
        prompt + "\n\nRespond with ONLY a single JSON object. No prose, no code fences.",
        system=system,
    )
    return parse_json(reply)


def parse_json(text: str) -> dict:
    """Tolerant JSON parse: strips ```json fences and surrounding prose."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise ValueError(f"Claude did not return JSON:\n{text}")
