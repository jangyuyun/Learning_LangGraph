"""Call OpenAI's Responses API with a ChatGPT plan token or API key."""

import json
import os
import time
from pathlib import Path

from openai import AsyncOpenAI, omit


def _read_chatgpt_access_token(filename: str) -> str:
    """Read the active credential from a ChatGPT plan CLI session file."""
    try:
        path = Path(filename).expanduser()
        path = Path(__file__).resolve().parents[1] / path
        session = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, RuntimeError, ValueError):
        raise RuntimeError("Could not read the session JSON in CHATGPT_OAUTH_TOKEN_FILE.") from None

    try:
        profile = session["profiles"][session["active"]]
        credentials = profile["credentials"]
        token = credentials["access_token"]
        expires_at = credentials["expires_at"]
    except (IndexError, KeyError, TypeError):
        raise RuntimeError(
            "CHATGPT_OAUTH_TOKEN_FILE has no signed-in active profile. Sign in with the ChatGPT plan CLI."
        ) from None

    if not isinstance(token, str) or not token.strip() or not isinstance(expires_at, (int, float)):
        raise RuntimeError("CHATGPT_OAUTH_TOKEN_FILE contains invalid access token data.")
    if profile.get("pending_refresh") or expires_at <= time.time():
        raise RuntimeError(
            "The ChatGPT session in CHATGPT_OAUTH_TOKEN_FILE needs renewal. "
            "Run `uv run cli.py refresh` in the ChatGPT plan CLI directory."
        )
    return token.strip()


async def ask_openai(
    prompt: str,
    system: str = "You are a helpful assistant.",
    *,
    json_object: bool = False,
) -> str:
    """Run a single stateless request and return the completed text."""
    token_file = os.getenv("CHATGPT_OAUTH_TOKEN_FILE", "").strip()
    if token_file:
        credential = _read_chatgpt_access_token(token_file)
    else:
        credential = (
            os.getenv("CHATGPT_ACCESS_TOKEN", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
        )
    if not credential:
        raise RuntimeError(
            "Set CHATGPT_OAUTH_TOKEN_FILE, CHATGPT_ACCESS_TOKEN, or OPENAI_API_KEY in .env or .evn."
        )

    model = os.getenv("OPENAI_MODEL", "gpt-6.2-sol")
    async with AsyncOpenAI(
        api_key=credential,
        base_url="https://api.openai.com/v1",
        max_retries=0,
    ) as client:
        async with await client.responses.create(
            model=model,
            input=[{"role": "user", "content": prompt}],
            instructions=system,
            store=False,
            stream=True,
            text={"format": {"type": "json_object"}} if json_object else omit,
        ) as stream:
            async for event in stream:
                if event.type == "response.completed":
                    reply = event.response.output_text.strip()
                    if not reply:
                        raise RuntimeError("OpenAI returned no text.")
                    return reply
                if event.type == "response.failed":
                    error = event.response.error
                    code = error.code if error else "unknown_error"
                    raise RuntimeError(f"OpenAI response failed ({code}).")
                if event.type == "response.incomplete":
                    details = event.response.incomplete_details
                    reason = details.reason if details else "unknown"
                    raise RuntimeError(f"OpenAI response incomplete ({reason}).")
                if event.type == "error":
                    raise RuntimeError(f"OpenAI stream error ({event.code}).")

    raise RuntimeError("OpenAI stream ended before the response completed.")


async def ask_openai_json(prompt: str, system: str = "You are a helpful assistant.") -> dict:
    """Ask OpenAI for a JSON object and parse it into a dict."""
    reply = await ask_openai(
        prompt + "\n\nRespond with a single JSON object.",
        system=system,
        json_object=True,
    )
    result = json.loads(reply)
    if not isinstance(result, dict):
        raise ValueError("OpenAI did not return a JSON object.")
    return result
