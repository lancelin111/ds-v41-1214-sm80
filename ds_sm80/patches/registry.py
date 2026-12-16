"""Declarative overlay patch specification, deterministic builder, and SHA256 verifier."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import py_compile
import shutil
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class TextEdit:
    """Single deterministic replacement anchor inside an upstream vLLM file."""

    label: str
    target: str
    replacement: str


@dataclasses.dataclass(frozen=True)
class FileOverlay:
    """All edits belonging to one upstream vLLM file."""

    domain: str
    vllm_relpath: str
    out_name: str
    summary: str
    edits: tuple[TextEdit, ...] = ()
    append_text: str = ""


def resolve_vllm_root() -> Path:
    try:
        import vllm  # type: ignore

        return Path(vllm.__file__).resolve().parent
    except Exception:
        fallback = Path("/usr/local/lib/python3.12/dist-packages/vllm")
        if fallback.is_dir():
            return fallback
        raise RuntimeError(
            "Unable to locate vllm package. Run inside `lazymio/vllm-backport:latest-sm80` "
            "or pass `--vllm-root`."
        )


def all_overlays() -> list[FileOverlay]:
    from .ampere_kernels import AMPERE_KERNEL_OVERLAYS
    from .dspark_spec import DSPARK_OVERLAYS
    from .memory import MEMORY_OVERLAYS
    from .protocol import PROTOCOL_OVERLAYS

    return [
        *MEMORY_OVERLAYS,
        *AMPERE_KERNEL_OVERLAYS,
        *DSPARK_OVERLAYS,
        *PROTOCOL_OVERLAYS,
    ]


def compute_sources_fingerprint() -> str:
    """Deterministic SHA256 over all patch-definition and kernel source modules."""
    pkg_root = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    source_files = sorted(
        list((pkg_root / "patches").glob("*.py"))
        + list((pkg_root / "kernels").glob("*.py"))
    )
    for sf in source_files:
        h.update(str(sf.relative_to(pkg_root)).encode("utf-8"))
        h.update(b"\0")
        h.update(sf.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def apply_overlay_text(source: str, overlay: FileOverlay) -> str:
    text = source
    for edit in overlay.edits:
        if edit.target not in text:
            raise AssertionError(
                f"Patch anchor `{edit.label}` not found in `{overlay.vllm_relpath}`. "
                "Verify the base image matches `lazymio/vllm-backport:latest-sm80`."
            )
        text = text.replace(edit.target, edit.replacement, 1)
    if overlay.append_text:
        text = text + overlay.append_text
    return text


def build_all_overlays(
    out_dir: Path,
    vllm_root: Path | None = None,
    verify_compile: bool = True,
) -> dict:
    """Extract upstream files, apply all overlays, compile-check, and emit manifest.json."""
    root = vllm_root or resolve_vllm_root()
    out_dir.mkdir(parents=True, exist_ok=True)
    overlays = all_overlays()

    # Validate unique target files
    seen: set[str] = set()
    for ov in overlays:
        if ov.out_name in seen:
            raise ValueError(f"Duplicate overlay out_name: {ov.out_name}")
        seen.add(ov.out_name)

    manifest_files: dict[str, dict[str, str]] = {}
    for ov in overlays:
        src = root / ov.vllm_relpath
        if not src.is_file():
            raise FileNotFoundError(f"Upstream vLLM file missing: {src}")
        orig_copy = out_dir / f"{ov.out_name}.orig"
        shutil.copyfile(src, orig_copy)
        patched_text = apply_overlay_text(orig_copy.read_text(encoding="utf-8"), ov)
        dest = out_dir / ov.out_name
        dest.write_text(patched_text, encoding="utf-8")
        if verify_compile:
            py_compile.compile(str(dest), doraise=True)
        manifest_files[ov.out_name] = {
            "domain": ov.domain,
            "vllm_relpath": ov.vllm_relpath,
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
            "summary": ov.summary,
        }
        orig_copy.unlink(missing_ok=True)

    manifest = {
        "builder_sha256": compute_sources_fingerprint(),
        "overlay_count": len(overlays),
        "files": manifest_files,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
