"""Chat model factory: OpenAI-compatible endpoints (Groq, OpenAI, …) or native Gemini."""

from __future__ import annotations

import os

from langchain_openai import ChatOpenAI

from .config import LLMConfig, agent_llm_config, judge_llm_config


def make_chat_model(config: LLMConfig | None = None, *, temperature: float = 0.0):
    cfg = config or agent_llm_config()
    if cfg.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=cfg.model,
            google_api_key=cfg.api_key,
            max_retries=4,
            timeout=120,
        )
    kwargs: dict = {}
    effort = os.getenv("LLM_REASONING_EFFORT", "")
    if effort and "gpt-oss" in cfg.model:
        # Groq exposes reasoning_effort for gpt-oss models; low keeps latency and cost down.
        kwargs["reasoning_effort"] = effort
    return ChatOpenAI(
        model=cfg.model,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        temperature=temperature,
        timeout=120,
        max_retries=4,
        **kwargs,
    )


def make_judge_model(temperature: float = 0.0):
    return make_chat_model(judge_llm_config(), temperature=temperature)
