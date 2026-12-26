"""Render a chat template on a short conversation and look for common mistakes."""

import re
from typing import Any

from pydantic import BaseModel, Field

from adapterbridge.utils.jinja_sandbox import TemplateRenderError, render_sandboxed

DEFAULT_TEST_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello, world!"},
]

# (opening token, closing token, whether the generation prompt may leave it open)
_PAIRS = [
    ("<|im_start|>", "<|im_end|>", True),
    ("<|start_header_id|>", "<|end_header_id|>", False),
    ("<|start_header_id|>", "<|eot_id|>", True),
    ("[INST]", "[/INST]", False),
]
_FAMILIES = {"ChatML": "<|im_start|>", "Llama 3": "<|start_header_id|>", "Mistral": "[INST]"}


class ChatRoundTripResult(BaseModel):
    """Outcome of rendering a chat template."""

    success: bool
    rendered_prompt: str = ""
    issues: list[str] = Field(default_factory=list)
    has_delimiter_leakage: bool = False
    has_double_bos: bool = False
    has_system_truncation: bool = False


def _delimiter_problems(prompt: str) -> list[str]:
    problems = []
    for opening, closing, may_stay_open in _PAIRS:
        is_open = False
        for token in re.findall(f"{re.escape(opening)}|{re.escape(closing)}", prompt):
            if (token == opening) == is_open:
                problems.append(f"{token} where {closing if is_open else opening} was expected")
                break
            is_open = not is_open
        else:
            if is_open and not may_stay_open:
                problems.append(f"{opening} is never closed by {closing}")
    families = [name for name, token in _FAMILIES.items() if token in prompt]
    if len(families) > 1:
        problems.append(f"control tokens from different formats are mixed: {', '.join(families)}")
    return problems


def execute_chat_roundtrip_test(
    template_str: str,
    messages: list[dict[str, str]] | None = None,
    bos_token: str = "<s>",
    eos_token: str = "</s>",
) -> ChatRoundTripResult:
    """Render `template_str` in a sandbox and check the rendered prompt."""
    if not template_str or not template_str.strip():
        return ChatRoundTripResult(success=False, issues=["The chat template is empty."])
    test_messages = messages or DEFAULT_TEST_MESSAGES
    context: dict[str, Any] = {"messages": test_messages, "bos_token": bos_token, "eos_token": eos_token}
    try:
        prompt = render_sandboxed(template_str, add_generation_prompt=True, **context)
        without_generation = render_sandboxed(template_str, add_generation_prompt=False, **context)
    except TemplateRenderError as e:
        return ChatRoundTripResult(success=False, issues=[f"The chat template failed to render: {e}"])

    issues = []
    double_bos = any(prompt.startswith(bos * 2) for bos in {bos_token, "<s>", "<|begin_of_text|>"} if bos)
    if double_bos:
        issues.append("The prompt starts with two BOS tokens.")
    system = next((m["content"] for m in test_messages if m["role"] == "system"), None)
    truncated = system is not None and system not in prompt
    if truncated:
        issues.append("The system message is missing from the prompt.")
    leaks = _delimiter_problems(prompt)
    if leaks:
        issues.append(f"Unbalanced or mixed control tokens in the prompt: {'; '.join(leaks)}.")
    if "add_generation_prompt" in template_str and prompt == without_generation:
        issues.append("The template mentions add_generation_prompt but it changes nothing.")
    return ChatRoundTripResult(
        success=not issues,
        rendered_prompt=prompt,
        issues=issues,
        has_delimiter_leakage=bool(leaks),
        has_double_bos=double_bos,
        has_system_truncation=truncated,
    )
