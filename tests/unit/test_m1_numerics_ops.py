"""TDD unit tests for Track A Task 1.4: M1 reference ops & docs/NUMERICS.md spec."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def test_quantize_dynamic_int8_edge_cases_and_ties() -> None:
    """Cover zero vector, max-abs ties, -128 full-range, symmetric clamp, and round-trip."""
    from setun.ref.ops import dequantize_int8, quantize_dynamic_int8

    # 1. Zero vector -> scale 0.0, all zeros, no NaN
    q_zero, s_zero = quantize_dynamic_int8(np.zeros(16, dtype=np.float32))
    assert s_zero == 0.0 and q_zero.dtype == np.int8 and np.all(q_zero == 0)
    assert np.all(dequantize_int8(q_zero, s_zero) == 0.0)

    # 2. Max-abs ties [+v, -v] in symmetric mode [-127, +127]
    vec_tie = np.array([2.54, -2.54, 1.27, -0.01], dtype=np.float32)
    q_sym, s_sym = quantize_dynamic_int8(vec_tie, symmetric=True)
    assert pytest.approx(s_sym, rel=1e-6) == 2.54 / 127.0
    assert int(q_sym[0]) == 127 and int(q_sym[1]) == -127 and int(q_sym[2]) == 64
    recon = dequantize_int8(q_sym, s_sym)
    assert np.max(np.abs(recon - vec_tie)) <= (s_sym * 0.51)

    # 3. Full two's-complement mode (symmetric=False) hits -128 cleanly without overflow
    vec_neg = np.array([-12.8, 6.4, 12.7], dtype=np.float32)
    q_asym, s_asym = quantize_dynamic_int8(vec_neg, symmetric=False)
    assert pytest.approx(s_asym, rel=1e-6) == 12.8 / 128.0
    assert int(q_asym[0]) == -128 and int(q_asym[1]) == 64 and int(q_asym[2]) == 127

    with pytest.raises(ValueError, match="non-empty"):
        quantize_dynamic_int8(np.array([], dtype=np.float32))


def test_rmsnorm_and_subln_fp32_and_q16_newton_raphson() -> None:
    """Verify RMSNorm & SubLN across 1D/2D shapes, zero inputs, and LUT+NR rsqrt precision."""
    from setun.ref.ops import rmsnorm_ref, subln_ref

    rng = np.random.default_rng(7)
    x = rng.standard_normal((4, 64), dtype=np.float32) * 3.5
    w = rng.uniform(0.5, 1.5, size=(64,)).astype(np.float32)

    y_fp = rmsnorm_ref(x, w, eps=1e-5, mode="fp32")
    y_nr = rmsnorm_ref(x, w, eps=1e-5, mode="q16_nr")
    assert y_fp.shape == (4, 64) and y_fp.dtype == np.float32
    cos = float(np.dot(y_fp.ravel(), y_nr.ravel())) / (
        float(np.linalg.norm(y_fp)) * float(np.linalg.norm(y_nr))
    )
    assert cos >= 0.99999

    # Zero vector stays finite (0.0) due to eps > 0
    y_z = subln_ref(np.zeros(64, dtype=np.float32), w, eps=1e-5)
    assert np.all(y_z == 0.0) and np.all(np.isfinite(y_z))

    with pytest.raises(ValueError, match="mode"):
        rmsnorm_ref(x, w, mode="bad_mode")
    with pytest.raises(ValueError, match="eps"):
        rmsnorm_ref(x, w, eps=0.0)


def test_rope_cache_q15_vs_fp32_and_rotary_invariants() -> None:
    """Verify RoPE cos/sin table precision (fp32 vs int16 Q15) and norm preservation."""
    from setun.ref.ops import apply_rope_ref, build_rope_cache

    cos_f, sin_f = build_rope_cache(max_seq_len=32, head_dim=16, theta=10000.0, dtype="fp32")
    cos_q, sin_q = build_rope_cache(max_seq_len=32, head_dim=16, theta=10000.0, dtype="q15")
    assert cos_q.dtype == np.int16 and sin_q.dtype == np.int16
    assert np.max(np.abs((cos_q.astype(np.float32) / 32767.0) - cos_f)) < 4e-5

    rng = np.random.default_rng(19)
    q = rng.standard_normal((4, 16), dtype=np.float32)
    q_rot_f = apply_rope_ref(q, cos_f, sin_f, pos=11)
    q_rot_q = apply_rope_ref(q, cos_q, sin_q, pos=11)
    # RoPE is an orthogonal rotation -> preserves L2 norm per head
    np.testing.assert_allclose(
        np.linalg.norm(q_rot_f, axis=-1), np.linalg.norm(q, axis=-1), rtol=1e-5
    )
    np.testing.assert_allclose(q_rot_f, q_rot_q, atol=2e-4)

    with pytest.raises(ValueError, match="even"):
        build_rope_cache(max_seq_len=8, head_dim=15)
    with pytest.raises(ValueError, match="dtype"):
        build_rope_cache(max_seq_len=8, head_dim=8, dtype="int4")
    with pytest.raises(ValueError, match="pos"):
        apply_rope_ref(q, cos_f, sin_f, pos=99)


def test_swiglu_relu2_softmax_and_deterministic_argmax() -> None:
    """Verify outlier-safe SwiGLU, ReLU^2, Softmax (fp32 & fixed_q16), and tie-breaking argmax."""
    from setun.ref.ops import (
        greedy_argmax,
        relu2_glu_ref,
        relu2_ref,
        silu_ref,
        softmax_ref,
        swiglu_ref,
    )

    # Extreme negative/positive outliers must never overflow exp() to NaN
    extreme = np.array([-1000.0, 0.0, 2.0], dtype=np.float32)
    s_out = silu_ref(extreme)
    assert np.all(np.isfinite(s_out)) and s_out[0] == 0.0 and s_out[1] == 0.0

    up = np.array([3.0, 4.0, 2.0], dtype=np.float32)
    np.testing.assert_allclose(swiglu_ref(extreme, up), s_out * up, rtol=1e-6)
    np.testing.assert_allclose(
        relu2_ref(np.array([-3.0, 0.0, 2.5], dtype=np.float32)), [0.0, 0.0, 6.25]
    )
    np.testing.assert_allclose(
        relu2_glu_ref(
            np.array([-2.0, 3.0], dtype=np.float32), np.array([5.0, 2.0], dtype=np.float32)
        ),
        [0.0, 18.0],
    )

    # Softmax shift-invariance & fixed_q16 accuracy
    logits = np.array([1000.0, 1001.0, 998.0, 995.0], dtype=np.float32)
    p_fp = softmax_ref(logits, mode="fp32")
    p_fx = softmax_ref(logits, mode="fixed_q16")
    assert pytest.approx(float(np.sum(p_fp)), abs=1e-6) == 1.0
    assert pytest.approx(float(np.sum(p_fx)), abs=1e-4) == 1.0
    assert np.max(np.abs(p_fp - p_fx)) < 2e-3

    with pytest.raises(ValueError, match="mode"):
        softmax_ref(logits, mode="invalid")

    # Deterministic tie-breaking: lowest token ID must win exact ties
    tied = np.array([-1.0, 4.5, 2.0, 4.5, 3.0], dtype=np.float32)
    assert greedy_argmax(tied) == 1
    with pytest.raises(ValueError, match="1D"):
        greedy_argmax(np.zeros((2, 2), dtype=np.float32))


def test_numerics_md_m1_sections_and_clean_latex() -> None:
    """Ensure docs/NUMERICS.md documents all Task 1.4 M1 operators and has no corrupted tabs."""
    text = Path("docs/NUMERICS.md").read_text(encoding="utf-8")
    assert "\text" not in text, "Corrupted tab character in LaTeX \\text macro"
    for required in ("SubLN", "RoPE", "SwiGLU", "ReLU", "Softmax", "argmax"):
        assert required in text, f"Missing {required!r} specification in docs/NUMERICS.md"
