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
        allowed_budget, _ = rate_limiter.check_and_increment_daily_budget(effective_scope)
        if not allowed_budget:
            raise RuntimeError("Daily LLM safety budget exceeded. Please try again tomorrow or increase MAX_DAILY_LLM_BUDGET.")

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
        models_to_try = [self.model_name] + [m for m in self.MODELS if m != self.model_name]
        last_error = None

        for model in models_to_try:
            try:
                chat_completion = client.chat.completions.create(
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
                elif "429" in err_str or "rate_limit" in err_str.lower():
                    continue
                continue

        # Try LangChain fallback
        try:
            lc_llm = ChatGroq(
                groq_api_key=active_key,
                model_name="qwen/qwen3.8-27b",
                temperature=temperature,
                max_tokens=effective_max_tokens,
                timeout=security_config.LLM_TIMEOUT_SECONDS,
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
            last_error = Exception(_sanitize_llm_error(e, active_key))

        err_msg = str(last_error) if last_error else "Unknown LLM error"
        if "429" in err_msg or "rate_limit" in err_msg.lower():
            raise Exception("You have reached your Groq API rate limit. Please wait a moment or update your API key in Settings.")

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
