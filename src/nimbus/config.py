"""Runtime configuration: paths, LLM endpoints, and the frozen evaluation date."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "corpus"
DATA_DIR = ROOT / "data"
TRACES_DIR = ROOT / "traces"
EVALS_DIR = ROOT / "evals"

load_dotenv(ROOT / ".env", override=False)


@dataclass(frozen=True)
class LLMConfig:
    provider: str  # "openai" (any OpenAI-compatible endpoint) or "gemini" (native Google SDK)
    api_key: str
    base_url: str
    model: str


def agent_llm_config() -> LLMConfig:
    """Model used by the agent and the baseline."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    model = os.getenv("LLM_MODEL", "").strip()
    if provider == "gemini":
        api_key = (
            os.getenv("LLM_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or ""
        )
        return LLMConfig(
            provider="gemini",
            api_key=api_key,
            base_url="",
            model=model or "gemini-2.5-flash",
        )
    api_key = (
        os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    )
    base_url = os.getenv("LLM_BASE_URL") or "https://api.groq.com/openai/v1"
    model = model or "openai/gpt-oss-120b"
    if not api_key:
        raise RuntimeError(
            "No LLM key configured. Set LLM_API_KEY (or GROQ_API_KEY / GEMINI_API_KEY) in .env — "
            "see .env.example."
        )
    return LLMConfig(provider="openai", api_key=api_key, base_url=base_url, model=model)


def judge_llm_config() -> LLMConfig:
    """Cross-family judge endpoint. Falls back to Gemini, then to the agent config."""
    provider = os.getenv("JUDGE_PROVIDER", "").strip().lower()
    model = os.getenv("JUDGE_MODEL", "").strip()
    explicit_key = os.getenv("JUDGE_API_KEY", "").strip()
    if provider == "gemini":
        api_key = explicit_key or os.getenv("GEMINI_API_KEY") or ""
        if api_key:
            return LLMConfig(
                provider="gemini", api_key=api_key, base_url="", model=model or "gemini-2.5-flash"
            )
    if provider == "openai" or explicit_key or os.getenv("JUDGE_BASE_URL"):
        api_key = explicit_key or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        if api_key:
            return LLMConfig(
                provider="openai",
                api_key=api_key,
                base_url=os.getenv("JUDGE_BASE_URL") or "https://api.groq.com/openai/v1",
                model=model or "qwen/qwen3.8-27b",
            )
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    if gemini_key:
        return LLMConfig(
            provider="gemini",
            api_key=gemini_key,
            base_url="",
            model=model or "gemini-2.5-flash",
        )
    return agent_llm_config()


def as_of_date() -> date:
    """Date used by refund eligibility checks.

    Set AS_OF_DATE=YYYY-MM-DD to freeze the clock for reproducible evals.
    """
    raw = os.getenv("AS_OF_DATE", "").strip()
    if raw:
        return date.fromisoformat(raw)
    return date.today()


def db_path() -> Path:
    override = os.getenv("NIMBUS_DB_PATH", "").strip()
    if override:
        return Path(override)
    return DATA_DIR / "nimbus.sqlite"
