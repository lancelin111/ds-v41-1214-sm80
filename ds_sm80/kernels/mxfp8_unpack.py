"""SM80 single-pass coalesced bitwise MXFP8-GEMV unpack kernel & 0-ULP reference math.

Why this kernel exists
----------------------
On NVIDIA Ampere (`sm_80`: A100, A800, CMP 170HX), there is no native Hopper FP8
Tensor Core GEMM. Stock vLLM keeps two full copies of MXFP8 dense/attention weights:
  1. 1-byte packed FP8 (`blocks` + E8M0-derived `factors`) for CuTe DSL decode GEMV;
  2. 2-byte dequantized BF16 for cuBLAS prefill GEMM (~2.4 GiB/GPU extra VRAM).

Here we keep only the 1-byte packed representation. During prefill (`M > 24`),
`_unpack_mxfp8_gemv_kernel` performs a single coalesced 512-byte tile load per CTA,
converts E4M3FN bytes directly into FP32 * 2^-120 using pure SM80 integer bit ops,
multiplies by `factors = 2^(s - 7) = scale * 2^120` (where the 2^+/-120 exponents cancel
exactly), and stores BF16 directly for cuBLAS Tensor Cores — eliminating both the
2.4 GiB/GPU BF16 duplicate and multi-pass PyTorch permute/view temporaries.

This module provides:
  - `TRITON_UNPACK_SOURCE`: exact Triton source injected into vLLM's `quantization.py`
  - `e4m3fn_byte_to_fp32_exact(byte)`: bit-exact IEEE reference for all 256 FP8 encodings
  - `e4m3fn_byte_to_fp32_sm80_bitwise(byte, scale_factor_u16)`: exact Python twin of the
    SM80 bitwise arithmetic used in the Triton kernel (tested across all 256 values).
"""

from __future__ import annotations

import math
import struct


def e4m3fn_byte_to_fp32_exact(raw: int) -> float:
    """IEEE FP8 E4M3FN (bias=7, no inf, NaN at exp=15 & mant=7) -> Python float."""
    raw &= 0xFF
    sign = -1.0 if (raw & 0x80) else 1.0
    exp = (raw >> 3) & 0x0F
    mant = raw & 0x07
    if exp == 0x0F and mant == 0x07:
        return math.nan
    if exp == 0:
        # Subnormal: (-1)^s * 2^(-6) * (mant / 8)
        return sign * math.ldexp(mant / 8.0, -6)
    return sign * math.ldexp(1.0 + mant / 8.0, exp - 7)


def e8m0_to_packed_bf16_factor(e8m0_u8: int) -> int:
    """Convert raw E8M0 exponent byte `s` (scale = 2^(s - 127)) to CuTe GEMV `factor` u16.

    In `ampere/gemv.py`, `factor` stores the BF16 bit pattern of `2^(s - 7)`:
      exponent field = (s - 7) + 127 = s + 120 (clamped to valid BF16 range in weights).
    Since raw E4M3FN bits shifted into FP32 produce `val * 2^-120`, multiplying by
    `factor = scale * 2^120` cancels the bias shift with 0-ULP exactness.
    """
    exp_bf16 = (e8m0_u8 & 0xFF) + 120
    if not (1 <= exp_bf16 <= 254):
        raise ValueError(f"E8M0 byte {e8m0_u8} outside normal BF16 factor range")
    return (exp_bf16 << 7) & 0xFFFF


def e4m3fn_byte_to_fp32_sm80_bitwise(raw: int, factor_u16: int) -> float:
    """Exact bit-for-bit scalar twin of `_unpack_mxfp8_gemv_kernel`'s SM80 bitwise path."""
    raw &= 0xFF
    mag = raw & 0x7F
    if mag == 0x7F:
        return math.nan
    scale_f32 = struct.unpack("<f", struct.pack("<I", (factor_u16 & 0xFFFF) << 16))[0]
    u32 = (((raw & 0x80) << 8) | (mag << 4)) << 16
    val_shifted = struct.unpack("<f", struct.pack("<I", u32 & 0xFFFFFFFF))[0]
    return val_shifted * scale_f32


TRITON_UNPACK_SOURCE = '''
import triton as _triton_40gb
import triton.language as _tl_40gb


@_triton_40gb.jit
def _unpack_mxfp8_gemv_kernel(
    blocks_ptr,
    factors_ptr,
    out_ptr,
    k_groups,
    K,
):
    pid = _tl_40gb.program_id(0)
    tile = pid // k_groups
    kg = pid - tile * k_groups

    # Load 1 coalesced 512-byte packed tile: [8 rows, 32 cols, 2 halves]
    r = _tl_40gb.arange(0, 8)[:, None]
    c = _tl_40gb.arange(0, 32)[None, :]
    base = pid * 512 + r * 64 + c * 2

    raw_lo = _tl_40gb.load(blocks_ptr + base).to(_tl_40gb.uint32)
    raw_hi = _tl_40gb.load(blocks_ptr + base + 1).to(_tl_40gb.uint32)

    # Exact E4M3FN -> FP32 * 2^-120 via pure SM80 bitwise ops,
    # multiplied by factors = 2^(s - 7) = scale * 2^120 -> exact dequantized BF16.
    f = _tl_40gb.load(factors_ptr + (tile // 2) * k_groups + kg).to(_tl_40gb.uint32)
    scale_f32 = _tl_40gb.cast((f & 0xFFFF) << 16, _tl_40gb.float32, bitcast=True)

    mag_lo = raw_lo & 0x7F
    u32_lo = (((raw_lo & 0x80) << 8) | (mag_lo << 4)) << 16
    v_lo = _tl_40gb.cast(u32_lo, _tl_40gb.float32, bitcast=True) * scale_f32
    v_lo = _tl_40gb.where(mag_lo == 0x7F, float("nan"), v_lo)

    mag_hi = raw_hi & 0x7F
    u32_hi = (((raw_hi & 0x80) << 8) | (mag_hi << 4)) << 16
    v_hi = _tl_40gb.cast(u32_hi, _tl_40gb.float32, bitcast=True) * scale_f32
    v_hi = _tl_40gb.where(mag_hi == 0x7F, float("nan"), v_hi)

    out_lo = v_lo.to(_tl_40gb.bfloat16)
    out_hi = v_hi.to(_tl_40gb.bfloat16)

    out_base_lo = (tile * 16 + r) * K + (kg * 32 + c)
    out_base_hi = (tile * 16 + 8 + r) * K + (kg * 32 + c)
    _tl_40gb.store(out_ptr + out_base_lo, out_lo)
    _tl_40gb.store(out_ptr + out_base_hi, out_hi)


def _triton_unpack_mxfp8_gemv_to_bf16(
    blocks: torch.Tensor, factors: torch.Tensor
) -> torch.Tensor:
    n_tiles, k_groups, _ = blocks.shape
    N = n_tiles * 16
    K = k_groups * 32
    out = torch.empty((N, K), dtype=torch.bfloat16, device=blocks.device)
    _unpack_mxfp8_gemv_kernel[(n_tiles * k_groups,)](
        blocks, factors, out, k_groups, K, num_warps=4
    )
    return out
'''
