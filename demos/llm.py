"""Select the LLM backend used by the demos."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
load_dotenv(ROOT / ".evn")

provider = os.getenv("LLM_PROVIDER", "claude").strip().lower()
if provider == "claude":
    from claude_llm import ask_claude as ask_llm
    from claude_llm import ask_claude_json as ask_llm_json
elif provider == "openai":
    from openai_llm import ask_openai as ask_llm
    from openai_llm import ask_openai_json as ask_llm_json
elif provider in ("antigravity", "google_antigravity", "google-antigravity"):
    from antigravity_llm import ask_antigravity as ask_llm
    from antigravity_llm import ask_antigravity_json as ask_llm_json
else:
    raise ValueError("Set LLM_PROVIDER to 'claude', 'openai', or 'antigravity'.")
