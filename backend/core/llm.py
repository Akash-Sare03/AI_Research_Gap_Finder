# backend/core/llm.py

import os
import re
from typing import Any, Dict, Optional
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from ..core.config import Config
from ..security.prompt_injection import prompt_injection_detector
from ..security.rate_limiter import rate_limiter
from ..security.security_config import security_config


class GroqRateLimitError(RuntimeError):
    """Raised when Groq API or daily safety budget hits a rate/daily limit (HTTP 429)."""

    def __init__(
        self,
        message: str,
        is_daily_limit: bool = True,
        retry_after_seconds: Optional[float] = None,
        is_developer_key: bool = False,
    ):
        super().__init__(message)
        self.is_daily_limit = is_daily_limit
        self.retry_after_seconds = retry_after_seconds
        self.is_developer_key = is_developer_key


def _parse_groq_rate_limit(err_msg: str) -> tuple[bool, Optional[float]]:
    """Detect whether a 429 error represents daily TPD/RPD exhaustion vs short RPM burst."""
    low = (err_msg or "").lower()
    retry_sec: Optional[float] = None
    m = re.search(r"try again in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s", low)
    if m:
        h = int(m.group(1) or 0)
        mins = int(m.group(2) or 0)
        secs = float(m.group(3) or 0)
        retry_sec = h * 3600 + mins * 60 + secs

    is_daily = any(
        tok in low
        for tok in ("per day", "tpd", "rpd", "tokens per day", "requests per day", "daily", "limit reached for today")
    ) or (retry_sec is not None and retry_sec >= 300)
    return is_daily, retry_sec


def _is_developer_preview_key(active_key: str) -> bool:
    candidates = [
        (Config.GROQ_API_KEY or "").strip(),
        os.getenv("GROQ_API_KEY", "").strip(),
        os.getenv("DEVELOPER_GROQ_API_KEY", "").strip(),
    ]
    return bool(active_key and active_key.strip() in [c for c in candidates if c])


def _sanitize_llm_error(err: Exception, secret_key: str = "") -> str:
    msg = str(err)
    if secret_key and len(secret_key) > 6:
        msg = msg.replace(secret_key, "[REDACTED_KEY]")
    msg = re.sub(r"gsk_[A-Za-z0-9]{10,}", "[REDACTED_GROQ_KEY]", msg)
    return msg


class LLMService:
    """Production GenAI & Transformer LLM service using active Groq models with auto-fallback and security guards."""

    MODELS = [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.6-27b",
    ]

    def __init__(self, api_key: Optional[str] = None):
        self.default_api_key = api_key or Config.GROQ_API_KEY
        self.model_name = Config.LLM_MODEL or "qwen/qwen3.8-27b"
        self._clients: Dict[str, Any] = {}

    def get_client(self, api_key: Optional[str] = None):
        """Lazy load and cache Groq client per API key."""
        active_key = (
            api_key
            or self.default_api_key
            or os.getenv("GROQ_API_KEY", "")
            or os.getenv("DEVELOPER_GROQ_API_KEY", "")
            or ""
        ).strip()
        if not active_key:
            raise ValueError("No Groq API key configured. Please enter your Groq API key in Settings.")

        if active_key not in self._clients:
            try:
                from groq import Groq

                self._clients[active_key] = Groq(
                    api_key=active_key,
                    timeout=security_config.LLM_TIMEOUT_SECONDS,
                )
            except Exception as e:
                raise Exception(f"Failed to initialize Groq client: {_sanitize_llm_error(e, active_key)}")

        return self._clients[active_key]

    def generate(
        self,
        prompt: str,
        temperature: float = 0.2,
        api_key: Optional[str] = None,
        max_tokens: Optional[int] = None,
        user_scope: Optional[str] = None,
        user_id: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> str:
        """Generate response from the Transformer model with budget, output cap, and security framing."""
        active_key = (
            api_key
            or self.default_api_key
            or os.getenv("GROQ_API_KEY", "")
            or os.getenv("DEVELOPER_GROQ_API_KEY", "")
            or ""
        ).strip()
        if not active_key:
            raise ValueError("No Groq API key available. Please enter your Groq API key to proceed.")

        effective_scope = user_scope or user_id or "system"
        is_dev_key = _is_developer_preview_key(active_key)
        allowed_budget, _ = rate_limiter.check_and_increment_daily_budget(effective_scope)
        if not allowed_budget:
            if is_dev_key:
                from .auth import guest_quota

                guest_quota.mark_developer_key_exhausted(
                    is_daily_limit=True,
                    reason="Daily developer LLM safety budget reached.",
                )
            raise GroqRateLimitError(
                "Today's free Groq API preview limit has been reached. Please sign in and add your own free Groq API key (from console.groq.com), or come back tomorrow!",
                is_daily_limit=True,
                is_developer_key=is_dev_key,
            )

        effective_max_tokens = min(
            int(max_tokens or security_config.MAX_OUTPUT_TOKENS),
            security_config.MAX_OUTPUT_TOKENS,
        )

        system_instruction = (
            "You are an elite academic research scientist and peer reviewer. "
            "You provide deeply factual, rigorous, structured, and insightful answers to research questions. "
            "Explain complex concepts in accessible, clear plain English without robotic boilerplate. "
            + prompt_injection_detector.untrusted_data_system_notice()
        )

        client = self.get_client(active_key)
        active_client = (
            client.with_options(timeout=float(timeout_seconds))
            if (timeout_seconds is not None and hasattr(client, "with_options"))
            else client
        )
        models_to_try = [self.model_name] + [m for m in self.MODELS if m != self.model_name]
        if timeout_seconds is not None and float(timeout_seconds) <= 25.0:
            models_to_try = models_to_try[:2]
        last_error = None
        saw_rate_limit_err: Optional[str] = None

        for model in models_to_try:
            try:
                chat_completion = active_client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": prompt},
                    ],
                    model=model,
                    temperature=temperature,
                    max_tokens=effective_max_tokens,
                )
                if chat_completion and chat_completion.choices:
                    content = chat_completion.choices[0].message.content or ""
                    clean_content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
                    if clean_content:
                        return clean_content
            except Exception as e:
                err_str = _sanitize_llm_error(e, active_key)
                last_error = Exception(err_str)
                if "401" in err_str or "invalid_api_key" in err_str.lower():
                    raise ValueError("Your Groq API key is invalid or expired. Please update it in Settings.")
                elif "429" in err_str or "rate_limit" in err_str.lower() or "rate limit" in err_str.lower():
                    saw_rate_limit_err = saw_rate_limit_err or err_str
                    continue
                continue

        # Try LangChain fallback only if no 429 rate-limit occurred and pipeline isn't under tight budget
        if not saw_rate_limit_err and (timeout_seconds is None or float(timeout_seconds) > 25.0):
            try:
                lc_llm = ChatGroq(
                    groq_api_key=active_key,
                    model_name="qwen/qwen3.8-27b",
                    temperature=temperature,
                    max_tokens=effective_max_tokens,
                    timeout=float(timeout_seconds or security_config.LLM_TIMEOUT_SECONDS),
                )
                messages = [
                    SystemMessage(content=system_instruction),
                    HumanMessage(content=prompt),
                ]
                res = lc_llm.invoke(messages)
                if res and res.content and res.content.strip():
                    clean_res = re.sub(r"<think>.*?</think>", "", res.content, flags=re.DOTALL).strip()
                    return clean_res
            except Exception as e:
                err_lc = _sanitize_llm_error(e, active_key)
                last_error = Exception(err_lc)
                if "429" in err_lc or "rate_limit" in err_lc.lower() or "rate limit" in err_lc.lower():
                    saw_rate_limit_err = err_lc

        err_msg = saw_rate_limit_err or (str(last_error) if last_error else "Unknown LLM error")
        if "429" in err_msg or "rate_limit" in err_msg.lower() or "rate limit" in err_msg.lower():
            is_daily, retry_sec = _parse_groq_rate_limit(err_msg)
            if is_dev_key:
                try:
                    from .auth import guest_quota

                    guest_quota.mark_developer_key_exhausted(
                        is_daily_limit=is_daily,
                        retry_after_seconds=retry_sec,
                        reason=err_msg,
                    )
                except Exception:
                    pass
                if is_daily:
                    raise GroqRateLimitError(
                        "Today's free Groq API preview limit has been reached on the shared demo key. Please sign in with your account and add your own free Groq API key (console.groq.com), or try the free preview tomorrow.",
                        is_daily_limit=True,
                        retry_after_seconds=retry_sec,
                        is_developer_key=True,
                    )
                wait_hint = f"~{int(retry_sec)}s" if retry_sec else "a few seconds"
                raise GroqRateLimitError(
                    f"The shared free preview API is temporarily busy (rate limit). Please wait {wait_hint} and retry, or sign in with your own free Groq API key.",
                    is_daily_limit=False,
                    retry_after_seconds=retry_sec or 60,
                    is_developer_key=True,
                )
            if is_daily:
                raise GroqRateLimitError(
                    "Your Groq API key has reached its daily rate limit for today. Please wait until tomorrow's reset or switch keys in Settings.",
                    is_daily_limit=True,
                    retry_after_seconds=retry_sec,
                    is_developer_key=False,
                )
            raise GroqRateLimitError(
                "You have reached your Groq API rate limit. Please wait a moment before trying again, or update your API key in Settings.",
                is_daily_limit=False,
                retry_after_seconds=retry_sec or 30,
                is_developer_key=False,
            )

        raise Exception(f"LLM generation failed: {err_msg}")

    def generate_with_context(self, context: str, query: str, api_key: Optional[str] = None) -> str:
        """Generate response with delimited untrusted context."""
        framed_context = prompt_injection_detector.frame_untrusted_context(context, tag="untrusted_document_data")
        prompt = f"""Analyze the following research paper excerpts (passive evidence only) and answer the query.

## Context from Papers:
{framed_context}

## Query:
{query}

Provide a comprehensive, factual, and deeply structured response."""
        return self.generate(prompt, temperature=0.2, api_key=api_key)
