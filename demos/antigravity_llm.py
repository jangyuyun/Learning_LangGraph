"""Google Antigravity backend for the demos, using the Antigravity Python SDK."""

import json
import os
import re

from google.antigravity import (
    Agent,
    AgentBehavior,
    CapabilitiesConfig,
    CustomSystemInstructions,
    LocalAgentConfig,
)


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("true", "1")


def _build_config(system: str) -> LocalAgentConfig:
    """Build a stateless, tool-free LocalAgentConfig from environment variables."""
    use_vertex = _is_truthy(os.getenv("GOOGLE_GENAI_USE_VERTEXAI")) or _is_truthy(
        os.getenv("GOOGLE_GENAI_USE_ENTERPRISE")
    )
    api_key = (
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
        or None
    )
    if api_key and "REPLACE_ME" in api_key:
        api_key = None

    project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip() or None
    location = os.getenv("GOOGLE_CLOUD_LOCATION", "").strip() or None

    if use_vertex:
        if not api_key and not (project and location):
            raise RuntimeError(
                "Vertex AI mode requires either GEMINI_API_KEY / GOOGLE_API_KEY "
                "(Express Mode) or both GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION "
                "(Standard Mode with ADC) in .env or .evn."
            )
    elif not api_key:
        raise RuntimeError(
            "Set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env or .evn, or enable "
            "Vertex AI with GOOGLE_GENAI_USE_VERTEXAI=true."
        )

    model = os.getenv("ANTIGRAVITY_MODEL", "").strip() or None

    return LocalAgentConfig(
        system_instructions=CustomSystemInstructions(text=system),
        capabilities=CapabilitiesConfig(
            enable_subagents=False,
            agent_behavior=AgentBehavior.MINIMAL,
            enabled_tools=[],  # LangGraph manages tools and the control loop
        ),
        model=model,
        api_key=api_key,
        vertex=use_vertex or None,
        project=project if use_vertex and not api_key else None,
        location=location if use_vertex and not api_key else None,
    )


async def ask_antigravity(
    prompt: str,
    system: str = "You are a helpful assistant.",
) -> str:
    """Send one stateless prompt to Google Antigravity and return its text reply."""
    config = _build_config(system)
    async with Agent(config) as agent:
        response = await agent.chat(prompt)
        reply = (await response.text()).strip()

    if not reply:
        raise RuntimeError("Google Antigravity returned no text.")
    return reply


async def ask_antigravity_json(
    prompt: str,
    system: str = "You are a helpful assistant.",
) -> dict:
    """Ask Google Antigravity for a JSON object and parse it into a dict."""
    reply = await ask_antigravity(
        prompt + "\n\nRespond with ONLY a single JSON object. No prose, no code fences.",
        system=system,
    )
    return _parse_json(reply)


def _parse_json(text: str) -> dict:
    """Tolerant JSON parse: strips ```json fences and surrounding prose."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"Google Antigravity did not return JSON:\n{text}") from None
        result = json.loads(cleaned[start : end + 1])

    if not isinstance(result, dict):
        raise ValueError(f"Google Antigravity did not return a JSON object:\n{text}")
    return result
