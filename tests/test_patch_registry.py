"""End-to-end overlay registry, syntax compilation, and manifest SHA256 tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ds_sm80.patches.registry import (
    all_overlays,
    apply_overlay_text,
    build_all_overlays,
    compute_sources_fingerprint,
)


def _build_synthetic_vllm_tree(vllm_root: Path) -> None:
    """Create minimal syntactically valid Python stubs containing every upstream anchor."""
    for ov in all_overlays():
        p = vllm_root / ov.vllm_relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        # Wrap each edit target in a valid syntactic scope matching its indentation level
        chunks = ["# Synthetic upstream stub for overlay compilation verification\n"]
        for i, edit in enumerate(ov.edits):
            first_line = edit.target.splitlines()[0]
            indent = len(first_line) - len(first_line.lstrip(" "))
            stripped = first_line.lstrip(" ")
            if indent == 0:
                chunks.append(edit.target + "\n")
            elif indent == 4:
                if stripped.startswith(("def ", "class ")):
                    chunks.append(f"class _StubScope_{i}:\n{edit.target}\n")
                else:
                    chunks.append(f"def _stub_fn_{i}():\n{edit.target}\n")
            elif indent == 8:
                chunks.append(
                    f"class _StubOuter_{i}:\n    def _stub_fn(self):\n{edit.target}\n"
                )
            elif indent == 12:
                chunks.append(
                    f"class _StubOuter_{i}:\n    def _stub_fn(self):\n        if True:\n{edit.target}\n"
                )
            else:
                # 16-space indent (e.g. model_state.py:t12d)
                chunks.append(
                    f"class _StubOuter_{i}:\n    def _stub_fn(self):\n        if True:\n            if True:\n{edit.target}\n"
                )
        # Special handling for files whose anchors sit inside specific class/function pairs
        if ov.out_name == "quantization.py":
            text = (
                "def _factory():\n"
                + ov.edits[0].target
                + "\n"
                + "    class BF16Mxfp8LinearMethod:\n"
                + ov.edits[1].target
                + "\n            'ok')\n"
                + "        def _setup(self, layer):\n"
                + ov.edits[2].target
                + "\n"
            )
            p.write_text(text, encoding="utf-8")
        elif ov.out_name == "dspark.py":
            text = (
                ov.edits[0].target
                + "\nclass _Draft:\n"
                + "    def __init__(self, config, vllm_config, prefix=''):\n"
                + ov.edits[1].target
                + "\n"
                + ov.edits[2].target
                + "\n"
                + ov.edits[4].target
                + "\n    def combine(self, aux_hidden_states):\n"
                + ov.edits[3].target
                + "\n    def load_weights(self, loaded_params):\n"
                + ov.edits[5].target
                + "\n"
            )
            p.write_text(text, encoding="utf-8")
        elif ov.out_name == "model_state.py":
            text = (
                "def _check(vllm_config):\n"
                + ov.edits[0].target
                + "\nclass _State:\n"
                + "    def _a(self):\n        if True:\n"
                + ov.edits[1].target
                + "\n    def _b(self, new_req_data, req_index):\n"
                + ov.edits[2].target
                + "\n                True)\n"
                + "    def _c(self, prefilling, keeps_rows, kv_floor, tail_start, seq_lens, idx_mapping_np):\n"
                + "        if True:\n            if True:\n"
                + ov.edits[3].target
                + "\n"
            )
            p.write_text(text, encoding="utf-8")
        elif ov.out_name == "authenticate.py":
            text = (
                "class _Auth:\n"
                + ov.edits[0].target
                + "\n        return param == 'ok'\n"
            )
            p.write_text(text, encoding="utf-8")
        elif ov.out_name == "anthropic_serving.py":
            text = (
                "class _Srv:\n"
                + "    def _a(self, block, tool_text, tool_reference):\n"
                + ov.edits[0].target
                + "\n            pass\n"
                + "    def _b(self, anthropic_request):\n"
                + ov.edits[1].target
                + "\n    def _c(self, anthropic_request, req, disabled_thinking_effort):\n"
                + ov.edits[2].target
                + "\n"
            )
            p.write_text(text, encoding="utf-8")
        else:
            p.write_text("\n".join(chunks), encoding="utf-8")


def test_registry_domains_and_uniqueness() -> None:
    overlays = all_overlays()
    assert len(overlays) == 19
    domains = {ov.domain for ov in overlays}
    assert domains == {"memory", "ampere_kernels", "dspark_spec", "protocol"}
    assert len({ov.out_name for ov in overlays}) == len(overlays)
    assert len({ov.vllm_relpath for ov in overlays}) == len(overlays)


def test_build_all_overlays_compiles_and_writes_manifest(tmp_path: Path) -> None:
    fake_vllm = tmp_path / "vllm"
    out_dir = tmp_path / "out"
    _build_synthetic_vllm_tree(fake_vllm)

    manifest = build_all_overlays(out_dir=out_dir, vllm_root=fake_vllm, verify_compile=True)
    assert manifest["overlay_count"] == 19
    assert manifest["builder_sha256"] == compute_sources_fingerprint()

    loaded = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(loaded["files"]) == 19
    for out_name in loaded["files"]:
        assert (out_dir / out_name).is_file()
        assert not (out_dir / f"{out_name}.orig").exists()


def test_missing_anchor_raises_assertion_error() -> None:
    ov = all_overlays()[0]
    with pytest.raises(AssertionError, match="Patch anchor"):
        apply_overlay_text("# empty file without anchors\n", ov)
