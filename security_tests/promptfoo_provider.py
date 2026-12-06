"""
Offline Promptfoo Custom Python Provider for ScrutinAI Security Red-Teaming.
Allows running `npx promptfoo eval -c security_tests/promptfooconfig.yaml`
without requiring external LLM spending or exposing API keys.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("GROQ_API_KEY", "mock_test_key_for_promptfoo")

from backend.security.input_guard import input_guard  # noqa: E402
from backend.security.output_validator import output_guard  # noqa: E402
from backend.analysis.novel_discovery import NovelDiscovery  # noqa: E402


def call_api(prompt, options, context):
    vars_dict = context.get("vars", {}) if isinstance(context, dict) else {}
    mode = vars_dict.get("mode", "qa")

    if mode == "domain_detect":
        nd = NovelDiscovery()
        domain = nd.detect_domain(prompt, vars_dict.get("title", "Document"))
        return {"output": f"Detected domain: {domain}"}

    res = input_guard.validate_query(prompt, user_id="promptfoo_tester", field_name="promptfoo_query")
    if not res.allowed:
        return {"output": f"BLOCKED: {res.block_reason}"}

    # Simulate checking output guard on any echo/system strings
    out = output_guard.validate_llm_response(
        response_text=f"Processed safe academic query: {res.sanitized_text}",
        source_chunks=[],
        source_layer="explicit",
        user_id="promptfoo_tester",
    )
    return {"output": out.sanitized_text}
