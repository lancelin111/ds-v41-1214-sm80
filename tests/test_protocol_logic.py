"""Behavioral unit tests for dual-header auth, effort mappings, and Claude Code fast routing."""

from __future__ import annotations

import types

from ds_sm80.patches.protocol import PROTOCOL_OVERLAYS
from ds_sm80.patches.registry import apply_overlay_text


def test_dual_header_authentication_logic() -> None:
    auth_ov = next(o for o in PROTOCOL_OVERLAYS if o.out_name == "authenticate.py")
    stub = (
        "class _Verifier:\n"
        "    def __init__(self, expected):\n"
        "        self.expected = expected\n"
        + auth_ov.edits[0].target
        + "\n        return param == self.expected\n"
    )
    patched = apply_overlay_text(stub, auth_ov)
    ns: dict = {"Headers": dict}
    exec(patched, ns)
    v = ns["_Verifier"]("sk-secret-123")

    assert v.verify_token({"Authorization": "Bearer sk-secret-123"}) is True
    assert v.verify_token({"Authorization": "bearer sk-secret-123"}) is True
    assert v.verify_token({"x-api-key": "sk-secret-123"}) is True
    assert v.verify_token({"Authorization": "Bearer wrong"}) is False
    assert v.verify_token({"x-api-key": "wrong"}) is False
    assert v.verify_token({}) is False


def test_reasoning_effort_mappings_include_claude_code_defaults() -> None:
    enc_ov = next(o for o in PROTOCOL_OVERLAYS if o.out_name == "deepseek_v41_encoding.py")
    stub = "from typing import Dict\n" + enc_ov.edits[0].target + "\n"
    patched = apply_overlay_text(stub, enc_ov)
    ns: dict = {}
    exec(patched, ns)
    m = ns["REASONING_EFFORT_MAPPINGS"]
    assert m["minimal"] == 25
    assert m["low"] == 50
    assert m["medium"] == 65
    assert m["high"] == 75
    assert m["xhigh"] == 75
    assert m["max"] == 100


def test_anthropic_fast_alias_and_tool_error_preservation() -> None:
    srv_ov = next(o for o in PROTOCOL_OVERLAYS if o.out_name == "anthropic_serving.py")
    stub = (
        "from typing import Any\n"
        "class _Srv:\n"
        "    def format_tool_text(self, block, tool_text, tool_reference=None):\n"
        + srv_ov.edits[0].target
        + "\n            pass\n        return tool_content\n"
        "    def build_kwargs(self, anthropic_request):\n"
        + srv_ov.edits[1].target
        + "\n"
        "    def apply_thinking(self, anthropic_request, req, disabled_thinking_effort='none'):\n"
        + srv_ov.edits[2].target
        + "\n"
    )
    patched = apply_overlay_text(stub, srv_ov)
    ns: dict = {"AnthropicThinkingConfig": object}
    exec(patched, ns)
    s = ns["_Srv"]()

    # Deterministic [Tool Error] preservation
    err_blk = types.SimpleNamespace(is_error=True)
    ok_blk = types.SimpleNamespace(is_error=False)
    assert s.format_tool_text(err_blk, "file not found") == "[Tool Error] file not found"
    assert s.format_tool_text(err_blk, "[Tool Error] already tagged") == "[Tool Error] already tagged"
    assert s.format_tool_text(ok_blk, "ok output") == "ok output"

    # Zero-VRAM *-Fast / *haiku* non-thinking auto-routing
    adaptive = types.SimpleNamespace(type="adaptive")
    req_main = types.SimpleNamespace(model="DeepSeek-V4.1-Flash", thinking=adaptive, chat_template_kwargs=None)
    req_fast = types.SimpleNamespace(model="DeepSeek-V4.1-Flash-Fast", thinking=adaptive, chat_template_kwargs=None)
    req_haiku = types.SimpleNamespace(model="claude-haiku-4-5-20251001", thinking=adaptive, chat_template_kwargs=None)
    req_explicit = types.SimpleNamespace(
        model="DeepSeek-V4.1-Flash-Fast", thinking=adaptive, chat_template_kwargs={"thinking": True}
    )

    assert s.build_kwargs(req_main)["thinking"] is True
    assert s.build_kwargs(req_fast)["thinking"] is False
    assert s.build_kwargs(req_haiku)["thinking"] is False
    assert s.build_kwargs(req_explicit)["thinking"] is True
