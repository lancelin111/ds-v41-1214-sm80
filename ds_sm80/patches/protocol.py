"""OpenAI + Anthropic (Claude Code) authentication, effort mapping, and dual-route overlays."""

from __future__ import annotations

from .registry import FileOverlay, TextEdit

PROTOCOL_OVERLAYS: tuple[FileOverlay, ...] = (
    # 1. authenticate.py: accept both OpenAI Bearer and Anthropic x-api-key headers
    FileOverlay(
        domain="protocol",
        vllm_relpath="entrypoints/serve/middleware/authenticate.py",
        out_name="authenticate.py",
        summary="Unified Authorization: Bearer + x-api-key middleware",
        edits=(
            TextEdit(
                label="authenticate.py:t16",
                target='''    def verify_token(self, headers: Headers) -> bool:
        authorization_header_value = headers.get("Authorization")
        if not authorization_header_value:
            return False

        scheme, _, param = authorization_header_value.partition(" ")
        if scheme.lower() != "bearer":
            return False''',
                replacement='''    def verify_token(self, headers: Headers) -> bool:
        param = None
        authorization_header_value = headers.get("Authorization")
        if authorization_header_value:
            scheme, _, token = authorization_header_value.partition(" ")
            if scheme.lower() == "bearer" and token:
                param = token
        if not param:
            param = headers.get("x-api-key")
        if not param:
            return False''',
            ),
        ),
    ),
    # 2. deepseek_v41_encoding.py: add minimal/medium reasoning effort levels
    FileOverlay(
        domain="protocol",
        vllm_relpath="tokenizers/deepseek_v41_encoding.py",
        out_name="deepseek_v41_encoding.py",
        summary="Add minimal (25) and medium (65) reasoning effort mappings for Claude Code defaults",
        edits=(
            TextEdit(
                label="deepseek_v41_encoding.py:t17",
                target='''REASONING_EFFORT_MAPPINGS: Dict[str, int] = {
    "low": 50,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}''',
                replacement='''REASONING_EFFORT_MAPPINGS: Dict[str, int] = {
    "minimal": 25,
    "low": 50,
    "medium": 65,
    "high": 75,
    "xhigh": 75,
    "max": 100,
}''',
            ),
        ),
    ),
    # 3. anthropic/serving.py: deterministic [Tool Error] + zero-VRAM *-Fast / *haiku* non-thinking route
    FileOverlay(
        domain="protocol",
        vllm_relpath="entrypoints/anthropic/serving.py",
        out_name="anthropic_serving.py",
        summary="Zero-VRAM *-Fast/*haiku* non-thinking Explore routing & deterministic [Tool Error] preservation",
        edits=(
            TextEdit(
                label="anthropic_serving.py:t18a",
                target='''        tool_content: str | list[dict[str, Any]] = tool_text or ""
        if tool_reference:''',
                replacement='''        if getattr(block, "is_error", False):
            if not tool_text.lstrip().startswith(("[Tool Error]", "Error", "Exit code")):
                tool_text = f"[Tool Error] {tool_text}" if tool_text else "[Tool Error]"

        tool_content: str | list[dict[str, Any]] = tool_text or ""
        if tool_reference:''',
            ),
            TextEdit(
                label="anthropic_serving.py:t18b",
                target='''        kwargs = dict(anthropic_request.chat_template_kwargs or {})
        if "thinking" not in kwargs and "enable_thinking" not in kwargs:
            thinking = anthropic_request.thinking
            kwargs["thinking"] = thinking is not None and thinking.type not in (
                "disabled",
                "between_tools",
            )
        return kwargs''',
                replacement='''        kwargs = dict(anthropic_request.chat_template_kwargs or {})
        _m = (anthropic_request.model or "").lower()
        _is_fast = _m.endswith("-fast") or "haiku" in _m
        if "thinking" not in kwargs and "enable_thinking" not in kwargs:
            if _is_fast:
                kwargs["thinking"] = False
            else:
                thinking = anthropic_request.thinking
                kwargs["thinking"] = thinking is not None and thinking.type not in (
                    "disabled",
                    "between_tools",
                )
        return kwargs''',
            ),
            TextEdit(
                label="anthropic_serving.py:t18c",
                target='''        thinking: AnthropicThinkingConfig | None = anthropic_request.thinking
        if thinking is None:
            return

        if thinking.type in ("disabled", "between_tools"):
            # "none" clears enable_thinking for templates that honor it; models
            # that cannot disable thinking are configured with a low effort.
            req.reasoning_effort = disabled_thinking_effort
        elif thinking.type == "enabled":
            req.thinking_token_budget = thinking.budget_tokens''',
                replacement='''        _m = (anthropic_request.model or "").lower()
        _explicit_kw = anthropic_request.chat_template_kwargs or {}
        if (
            (_m.endswith("-fast") or "haiku" in _m)
            and "thinking" not in _explicit_kw
            and "enable_thinking" not in _explicit_kw
        ):
            req.reasoning_effort = disabled_thinking_effort
            return

        thinking: AnthropicThinkingConfig | None = anthropic_request.thinking
        if thinking is None:
            return

        if thinking.type in ("disabled", "between_tools"):
            # "none" clears enable_thinking for templates that honor it; models
            # that cannot disable thinking are configured with a low effort.
            req.reasoning_effort = disabled_thinking_effort
        elif thinking.type == "enabled":
            req.thinking_token_budget = thinking.budget_tokens''',
            ),
        ),
    ),
)
