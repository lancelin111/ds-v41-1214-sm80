"""0-ULP equivalence tests for the SM80 bitwise MXFP8-GEMV unpack kernel math."""

from __future__ import annotations

import math

import pytest

from ds_sm80.kernels.mxfp8_unpack import (
    TRITON_UNPACK_SOURCE,
    e4m3fn_byte_to_fp32_exact,
    e4m3fn_byte_to_fp32_sm80_bitwise,
    e8m0_to_packed_bf16_factor,
)


@pytest.mark.parametrize("e8m0_byte", [100, 115, 120, 127, 130, 134])
def test_all_256_e4m3fn_codes_match_ieee_exact(e8m0_byte: int) -> None:
    """Every single FP8 E4M3FN encoding (normals, subnormals, +/-0, NaN) must be 0-ULP exact."""
    factor = e8m0_to_packed_bf16_factor(e8m0_byte)
    scale = math.ldexp(1.0, e8m0_byte - 127)

    for raw in range(256):
        ref = e4m3fn_byte_to_fp32_exact(raw) * scale
        got = e4m3fn_byte_to_fp32_sm80_bitwise(raw, factor)
        if math.isnan(ref):
            assert math.isnan(got), f"raw=0x{raw:02x} expected NaN, got {got}"
        else:
            assert got == ref, f"raw=0x{raw:02x} e8m0={e8m0_byte}: got={got!r} != ref={ref!r}"
            if ref == 0.0:
                assert math.copysign(1.0, got) == math.copysign(1.0, ref)


def test_triton_kernel_source_exports_expected_symbols() -> None:
    assert "def _unpack_mxfp8_gemv_kernel(" in TRITON_UNPACK_SOURCE
    assert "def _triton_unpack_mxfp8_gemv_to_bf16(" in TRITON_UNPACK_SOURCE
    assert "mag_lo == 0x7F" in TRITON_UNPACK_SOURCE
    assert "mag_hi == 0x7F" in TRITON_UNPACK_SOURCE
