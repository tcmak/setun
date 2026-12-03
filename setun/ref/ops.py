"""Golden integer reference operations for Season 1 (Task 1.4a)."""

from __future__ import annotations

import math

import numpy as np


def dot_bit_width(lanes: int, act_bits: int = 8) -> int:
    """Return signed bit width for an L-lane ternary dot product: ceil(log2(L * A_max + 1)) + 1."""
    a_max = 1 << (act_bits - 1)  # 128 for int8 (since -(-128) = +128)
    return math.ceil(math.log2(lanes * a_max + 1)) + 1


def group_sum_bit_width(group_size: int, act_bits: int = 8) -> int:
    """Return signed bit width for a group partial sum: ceil(log2(G * A_max + 1)) + 1."""
    a_max = 1 << (act_bits - 1)
    return math.ceil(math.log2(group_size * a_max + 1)) + 1


def lane_select_code(code: int, x: int) -> int:
    """Single-lane combinational reference: 2-bit code {00:0, 01:+1, 10:-1, 11:0} x signed int8."""
    if not (-128 <= x <= 127):
        raise ValueError(f"Activation {x} out of int8 range [-128, 127].")
    if code == 0b01:
        return int(x)
    if code == 0b10:
        return -int(x)
    # 0b00 and reserved 0b11 both evaluate to 0 in hardware per ADR-003
    return 0


def round_shift_right(val: int | np.ndarray, shift: int) -> int | np.ndarray:
    """Hardware-friendly round-half-up arithmetic right shift."""
    if shift < 0:
        raise ValueError(f"shift must be >= 0, got {shift}.")
    if shift == 0:
        return val
    bias = 1 << (shift - 1)
    return (val + bias) >> shift


def ternary_dot(trits: np.ndarray, activations: np.ndarray) -> int:
    """Compute a single L-lane ternary dot product in exact integer arithmetic."""
    w = np.asarray(trits, dtype=np.int64)
    x = np.asarray(activations, dtype=np.int64)
    if w.ndim != 1 or x.ndim != 1 or w.shape != x.shape:
        raise ValueError(f"Expected matching 1D vectors, got {w.shape} and {x.shape}.")
    if not np.isin(w, (-1, 0, 1)).all():
        raise ValueError("Trits must be in {-1, 0, +1}.")
    if np.any((x < -128) | (x > 127)):
        raise ValueError("Activations must fit in signed int8 [-128, 127].")
    return int(np.sum(w * x))


def group_accumulate(
    trits_group: np.ndarray,
    activations_group: np.ndarray,
    lanes: int | None = None,
) -> int:
    """Accumulate G/L beats of ternary_dot into a single group partial sum."""
    w = np.asarray(trits_group, dtype=np.int64)
    x = np.asarray(activations_group, dtype=np.int64)
    if w.ndim != 1 or x.ndim != 1 or w.shape != x.shape:
        raise ValueError(f"Expected matching 1D group vectors, got {w.shape} and {x.shape}.")
    g = w.shape[0]
    if lanes is None:
        lanes = g
    if g % lanes != 0:
        raise ValueError(f"Group size G={g} must be divisible by lanes L={lanes}.")

    partial = 0
    for b in range(0, g, lanes):
        partial += ternary_dot(w[b : b + lanes], x[b : b + lanes])
    return int(partial)


def apply_scale(group_partial_sum: int, scale_u16: int, shift: int = 0) -> int:
    """Multiply a signed group partial sum by a uint16 scale and optionally right-shift."""
    if not (0 <= scale_u16 <= 0xFFFF):
        raise ValueError(f"scale_u16 must be in [0, 65535], got {scale_u16}.")
    product = int(group_partial_sum) * int(scale_u16)
    return int(round_shift_right(product, shift))


def row_dot(
    row_trits: np.ndarray,
    activations: np.ndarray,
    row_scales: np.ndarray,
    group_size: int = 128,
    lanes: int = 64,
    shift: int = 0,
) -> int:
    """Compute one full output row of a grouped ternary GEMV (supports ragged K)."""
    w = np.asarray(row_trits, dtype=np.int64)
    x = np.asarray(activations, dtype=np.int64)
    s = np.asarray(row_scales, dtype=np.int64)

    if w.ndim != 1 or x.ndim != 1 or w.shape != x.shape:
        raise ValueError(f"Mismatched row/activation shapes: {w.shape} vs {x.shape}.")
    if group_size % lanes != 0:
        raise ValueError(f"group_size ({group_size}) must be a multiple of lanes ({lanes}).")

    k = w.shape[0]
    n_groups = (k + group_size - 1) // group_size
    if s.shape != (n_groups,):
        raise ValueError(
            f"Expected {n_groups} group scales for K={k}, G={group_size}, got {s.shape}."
        )
    if np.any((s < 0) | (s > 0xFFFF)):
        raise ValueError("Group scales must fit in uint16 [0, 65535].")

    k_pad = n_groups * group_size
    if k_pad != k:
        w_pad = np.zeros(k_pad, dtype=np.int64)
        x_pad = np.zeros(k_pad, dtype=np.int64)
        w_pad[:k] = w
        x_pad[:k] = x
    else:
        w_pad = w
        x_pad = x

    row_acc = 0
    for g_idx in range(n_groups):
        start = g_idx * group_size
        end = start + group_size
        p_g = group_accumulate(w_pad[start:end], x_pad[start:end], lanes=lanes)
        row_acc += apply_scale(p_g, int(s[g_idx]), shift=0)

    return int(round_shift_right(row_acc, shift))


def tile_gemv(
    weights: np.ndarray,
    activations: np.ndarray,
    scales: np.ndarray,
    group_size: int = 128,
    lanes: int = 64,
    rows: int = 4,
    shift: int = 0,
) -> np.ndarray:
    """Compute an (N x K) grouped ternary GEMV across R-row stripes (Task 2.4 oracle).

    Supports arbitrary N >= 1 (including N not divisible by rows) and ragged K >= 1
    (including K not divisible by group_size or lanes) with round-half-up right shift.
    """
    if rows < 1:
        raise ValueError(
            f"[setun/ref/ops.py:tile_gemv] invalid tile row count: expected rows >= 1, got {rows}."
        )
    if lanes < 1 or group_size < lanes or group_size % lanes != 0:
        raise ValueError(
            f"[setun/ref/ops.py:tile_gemv] invalid geometry: expected group_size ({group_size}) "
            f"to be a positive multiple of lanes ({lanes})."
        )
    if not (0 <= shift <= 30):
        raise ValueError(
            f"[setun/ref/ops.py:tile_gemv] invalid shift: expected shift in [0, 30], got {shift}."
        )

    w = np.asarray(weights, dtype=np.int64)
    x = np.asarray(activations, dtype=np.int64)
    s = np.asarray(scales, dtype=np.int64)

    if w.ndim != 2:
        raise ValueError(
            f"[setun/ref/ops.py:tile_gemv] expected 2D weights (N, K), got shape {w.shape}."
        )
    n_rows, k_cols = w.shape
    if n_rows < 1 or k_cols < 1:
        raise ValueError(
            f"[setun/ref/ops.py:tile_gemv] expected N >= 1 and K >= 1, "
            f"got (N={n_rows}, K={k_cols})."
        )
    if x.ndim != 1 or x.shape != (k_cols,):
        raise ValueError(
            f"[setun/ref/ops.py:tile_gemv] activation shape mismatch: expected ({k_cols},), "
            f"got {x.shape}."
        )

    n_groups = (k_cols + group_size - 1) // group_size
    if s.ndim != 2 or s.shape != (n_rows, n_groups):
        raise ValueError(
            f"[setun/ref/ops.py:tile_gemv] scale shape mismatch for N={n_rows}, K={k_cols}, "
            f"G={group_size}: expected ({n_rows}, {n_groups}), got {s.shape}."
        )

    out = np.empty(n_rows, dtype=np.int64)
    for r_idx in range(n_rows):
        out[r_idx] = row_dot(
            w[r_idx],
            x,
            s[r_idx],
            group_size=group_size,
            lanes=lanes,
            shift=shift,
        )
    return out


def requantize_int8(
    val: int,
    scale_u16: int,
    shift: int,
    *,
    symmetric: bool = False,
    in_bits: int = 48,
) -> tuple[int, bool]:
    """Scale, round-half-up shift (65-bit safe), and saturate a signed accumulator to int8.

    Returns `(q_int8, saturated)` matching `docs/NUMERICS.md` §4 bit-for-bit.
    """
    v = int(val)
    min_in = -(1 << (in_bits - 1))
    max_in = (1 << (in_bits - 1)) - 1
    if not (min_in <= v <= max_in):
        raise ValueError(
            f"[setun/ref/ops.py:requantize_int8] input out of signed {in_bits}-bit range "
            f"[{min_in}, {max_in}]: got {v}."
        )
    s_u16 = int(scale_u16)
    if not (0 <= s_u16 <= 0xFFFF):
        raise ValueError(
            f"[setun/ref/ops.py:requantize_int8] scale_u16 out of uint16 range [0, 65535]: "
            f"got {s_u16}."
        )
    sh = int(shift)
    if not (0 <= sh <= 62):
        raise ValueError(
            f"[setun/ref/ops.py:requantize_int8] shift out of range [0, 62]: got {sh}."
        )

    # Exact Python big-int product + 65-bit safe round-half-up shift
    prod = v * s_u16
    shifted = prod if sh == 0 else (prod + (1 << (sh - 1))) >> sh

    q_min = -127 if symmetric else -128
    q_max = 127
    if shifted < q_min:
        return q_min, True
    if shifted > q_max:
        return q_max, True
    return int(shifted), False


def requantize_vec_int8(
    vals: np.ndarray,
    scale_u16: int,
    shift: int,
    *,
    symmetric: bool = False,
    in_bits: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized wrapper around `requantize_int8` returning `(int8_arr, sat_bool_arr)`."""
    arr = np.asarray(vals)
    if arr.ndim != 1:
        raise ValueError(
            f"[setun/ref/ops.py:requantize_vec_int8] expected 1D array, got shape {arr.shape}."
        )
    out_q = np.empty(arr.shape[0], dtype=np.int8)
    out_sat = np.empty(arr.shape[0], dtype=bool)
    for idx, item in enumerate(arr.tolist()):
        q, sat = requantize_int8(
            int(item),
            scale_u16,
            shift,
            symmetric=symmetric,
            in_bits=in_bits,
        )
        out_q[idx] = q
        out_sat[idx] = sat
    return out_q, out_sat


def quantize_dynamic_int8(
    x: np.ndarray,
    *,
    symmetric: bool = True,
) -> tuple[np.ndarray, float]:
    """Quantize a non-empty float tensor to per-tensor/token int8 absmax + float32 scale."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("[setun/ref/ops.py:quantize_dynamic_int8] expected non-empty array.")
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0:
        return np.zeros(arr.shape, dtype=np.int8), 0.0
    if symmetric:
        scale = max_abs / 127.0
        q = np.clip(np.rint(arr / scale), -127.0, 127.0).astype(np.int8)
    else:
        scale = max_abs / 128.0
        q = np.clip(np.rint(arr / scale), -128.0, 127.0).astype(np.int8)
    return q, float(scale)


def dequantize_int8(x_q: np.ndarray, scale: float) -> np.ndarray:
    """Dequantize signed int8 activations back to float32 given per-token scale."""
    return (np.asarray(x_q, dtype=np.float32) * np.float32(scale)).astype(np.float32)


def _rsqrt_q16_nr(ms: np.ndarray) -> np.ndarray:
    """Range-reduced 256-entry Q16 LUT seed + 1-step Newton-Raphson rsqrt approximation."""
    mant, exp2 = np.frexp(ms.astype(np.float64))
    odd = (exp2 & 1) != 0
    m_even = np.where(odd, mant * 2.0, mant)
    e_even = np.where(odd, exp2 - 1, exp2)
    # Map m_even in [0.5, 2.0) onto 256 uniform bins
    idx = np.clip(np.floor((m_even - 0.5) * (256.0 / 1.5)), 0.0, 255.0).astype(np.int32)
    m_center = 0.5 + (idx.astype(np.float64) + 0.5) * (1.5 / 256.0)
    y0_q16 = np.rint((1.0 / np.sqrt(m_center)) * 65536.0) / 65536.0
    y1 = y0_q16 * (1.5 - 0.5 * m_even * y0_q16 * y0_q16)
    return np.ldexp(y1, -(e_even // 2)).astype(np.float32)


def rmsnorm_ref(
    x: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
    *,
    mode: str = "fp32",
) -> np.ndarray:
    """Reference RMSNorm over the last axis (`fp32` exact or `q16_nr` LUT+Newton-Raphson)."""
    if eps <= 0.0:
        raise ValueError(f"[setun/ref/ops.py:rmsnorm_ref] eps must be > 0, got {eps}.")
    if mode not in ("fp32", "q16_nr"):
        raise ValueError(
            f"[setun/ref/ops.py:rmsnorm_ref] unsupported mode {mode!r}: expected 'fp32'|'q16_nr'."
        )
    arr = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    ms = np.mean(arr * arr, axis=-1, keepdims=True) + np.float32(eps)
    inv_rms = (1.0 / np.sqrt(ms)).astype(np.float32) if mode == "fp32" else _rsqrt_q16_nr(ms)
    return (arr * inv_rms * w).astype(np.float32)


def subln_ref(
    x: np.ndarray,
    weight: np.ndarray,
    eps: float = 1e-5,
    *,
    mode: str = "fp32",
) -> np.ndarray:
    """BitNet 1.58-bit SubLN (inner-attention / inner-FFN RMSNorm before o_proj / down_proj)."""
    return rmsnorm_ref(x, weight, eps=eps, mode=mode)


def build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    *,
    dtype: str = "fp32",
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute half-dim RoPE (cos, sin) tables in 'fp32' or signed 'q15' int16."""
    if head_dim < 2 or (head_dim % 2) != 0:
        raise ValueError(
            f"[setun/ref/ops.py:build_rope_cache] head_dim must be positive & even, got {head_dim}."
        )
    if dtype not in ("fp32", "q15"):
        raise ValueError(
            f"[setun/ref/ops.py:build_rope_cache] dtype must be 'fp32' or 'q15', got {dtype!r}."
        )
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / float(head_dim)))
    angles = np.outer(np.arange(max_seq_len, dtype=np.float64), inv_freq)
    c = np.cos(angles)
    s = np.sin(angles)
    if dtype == "fp32":
        return c.astype(np.float32), s.astype(np.float32)
    c_q15 = np.clip(np.rint(c * 32767.0), -32767.0, 32767.0).astype(np.int16)
    s_q15 = np.clip(np.rint(s * 32767.0), -32767.0, 32767.0).astype(np.int16)
    return c_q15, s_q15


def apply_rope_ref(
    x: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    pos: int,
) -> np.ndarray:
    """Apply half-split rotary embedding at token position `pos` using fp32 or q15 tables."""
    if not (0 <= pos < cos.shape[0]):
        raise ValueError(
            f"[setun/ref/ops.py:apply_rope_ref] pos={pos} out of bounds [0, {cos.shape[0]})."
        )
    arr = np.asarray(x, dtype=np.float32)
    half = arr.shape[-1] // 2
    c_row = (
        cos[pos].astype(np.float32) / 32767.0
        if cos.dtype == np.int16
        else cos[pos].astype(np.float32)
    )
    s_row = (
        sin[pos].astype(np.float32) / 32767.0
        if sin.dtype == np.int16
        else sin[pos].astype(np.float32)
    )
    x1 = arr[..., :half]
    x2 = arr[..., half:]
    return np.concatenate([x1 * c_row - x2 * s_row, x2 * c_row + x1 * s_row], axis=-1).astype(
        np.float32
    )


def silu_ref(x: np.ndarray) -> np.ndarray:
    """Outlier-safe SiLU (`x * sigmoid(x)`) without overflow on large negative activations."""
    arr = np.asarray(x, dtype=np.float32)
    pos = arr >= 0.0
    z_pos = np.where(pos, arr, 0.0)
    z_neg = np.where(pos, 0.0, arr)
    exp_neg = np.exp(-z_pos)
    exp_pos = np.exp(z_neg)
    sig = np.where(pos, 1.0 / (1.0 + exp_neg), exp_pos / (1.0 + exp_pos))
    return (arr * sig).astype(np.float32)


def swiglu_ref(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """SwiGLU FFN activation (`silu(gate) * up`) used by BitNet-700M, Falcon-E, and Bonsai."""
    return (silu_ref(gate) * np.asarray(up, dtype=np.float32)).astype(np.float32)


def relu2_ref(x: np.ndarray) -> np.ndarray:
    """Squared ReLU (`max(x, 0)^2`) used by Microsoft bitnet-b1.58-2B-4T."""
    r = np.maximum(np.asarray(x, dtype=np.float32), 0.0)
    return (r * r).astype(np.float32)


def relu2_glu_ref(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Gated Squared-ReLU (`relu2(gate) * up`) FFN activation."""
    return (relu2_ref(gate) * np.asarray(up, dtype=np.float32)).astype(np.float32)


def softmax_ref(
    logits: np.ndarray,
    *,
    axis: int = -1,
    mode: str = "fp32",
) -> np.ndarray:
    """Max-subtracted Softmax in exact 'fp32' or base-2 polynomial 'fixed_q16'."""
    if mode not in ("fp32", "fixed_q16"):
        raise ValueError(
            f"[setun/ref/ops.py:softmax_ref] unsupported mode {mode!r}: 'fp32'|'fixed_q16'."
        )
    arr = np.asarray(logits, dtype=np.float32)
    z = arr - np.max(arr, axis=axis, keepdims=True)
    if mode == "fp32":
        e = np.exp(z)
        return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)
    # fixed_q16: e^z = 2^(z * log2(e)) with cubic 2^f on f in [0, 1) quantized to Q16
    u = np.clip(z.astype(np.float64) * 1.4426950408889634, -16.0, 0.0)
    k_floor = np.floor(u)
    f = u - k_floor
    p2 = 1.0 + f * (0.69314718 + f * (0.24022651 + f * 0.05550411))
    q_exp = np.rint(np.ldexp(p2, k_floor.astype(np.int32)) * 65536.0).astype(np.uint32)
    denom = np.maximum(np.sum(q_exp, axis=axis, keepdims=True), 1).astype(np.float32)
    return (q_exp.astype(np.float32) / denom).astype(np.float32)


def greedy_argmax(logits: np.ndarray) -> int:
    """Deterministic greedy token selection: lowest token ID strictly wins exact ties."""
    arr = np.asarray(logits)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"[setun/ref/ops.py:greedy_argmax] expected non-empty 1D logits, got {arr.shape}."
        )
    return int(np.argmax(arr))


def tile_gemv_fast(
    weights: np.ndarray,
    activations: np.ndarray,
    scales: np.ndarray,
    group_size: int = 128,
    lanes: int = 64,
    rows: int = 4,
    shift: int = 0,
) -> np.ndarray:
    """Vectorized int64 grouped ternary GEMV, 100% bit-identical to scalar `tile_gemv`."""
    if rows < 1:
        raise ValueError(f"[setun/ref/ops.py:tile_gemv_fast] expected rows >= 1, got {rows}.")
    if lanes < 1 or group_size < lanes or group_size % lanes != 0:
        raise ValueError(
            f"[setun/ref/ops.py:tile_gemv_fast] group_size ({group_size}) must be a multiple "
            f"of lanes ({lanes})."
        )
    if not (0 <= shift <= 30):
        raise ValueError(
            f"[setun/ref/ops.py:tile_gemv_fast] expected shift in [0, 30], got {shift}."
        )
    w = np.asarray(weights, dtype=np.int8)
    x = np.asarray(activations, dtype=np.int16)
    s = np.asarray(scales, dtype=np.int64)
    if w.ndim != 2 or w.shape[0] < 1 or w.shape[1] < 1:
        raise ValueError(f"[setun/ref/ops.py:tile_gemv_fast] invalid weight shape {w.shape}.")
    n_rows, k_cols = w.shape
    if x.ndim != 1 or x.shape != (k_cols,):
        raise ValueError(f"[setun/ref/ops.py:tile_gemv_fast] activation mismatch {x.shape}.")
    if np.any((x < -128) | (x > 127)):
        raise ValueError("[setun/ref/ops.py:tile_gemv_fast] activations out of int8 range.")
    n_groups = (k_cols + group_size - 1) // group_size
    if s.ndim != 2 or s.shape != (n_rows, n_groups) or np.any((s < 0) | (s > 0xFFFF)):
        raise ValueError("[setun/ref/ops.py:tile_gemv_fast] invalid uint16 group scales.")

    if k_cols <= 65536 and bool(np.all(s == s[:, :1])):
        x_f32 = x.astype(np.float32)
        dot_i64 = np.empty(n_rows, dtype=np.int64)
        for r0 in range(0, n_rows, 1024):
            r1 = min(r0 + 1024, n_rows)
            dot_i64[r0:r1] = (w[r0:r1].astype(np.float32) @ x_f32).astype(np.int64)
        row_acc = dot_i64 * s[:, 0]
        return row_acc if shift == 0 else (row_acc + np.int64(1 << (shift - 1))) >> np.int64(shift)

    k_pad = n_groups * group_size
    if k_pad != k_cols:
        w_pad = np.zeros((n_rows, k_pad), dtype=np.int16)
        x_pad = np.zeros(k_pad, dtype=np.int16)
        w_pad[:, :k_cols] = w
        x_pad[:k_cols] = x
    else:
        w_pad = w.astype(np.int16)
        x_pad = x

    w_grp = w_pad.reshape(n_rows, n_groups, group_size)
    x_grp = x_pad.reshape(n_groups, group_size)
    p_g = np.einsum("rgk,gk->rg", w_grp, x_grp, dtype=np.int64)
    row_acc = np.sum(p_g * s, axis=1, dtype=np.int64)
    if shift == 0:
        return row_acc
    return (row_acc + np.int64(1 << (shift - 1))) >> np.int64(shift)


def tile_gemm_fast(
    weights: np.ndarray,
    activations: np.ndarray,
    scales: np.ndarray,
    group_size: int = 128,
    lanes: int = 64,
    rows: int = 4,
    shift: int = 0,
) -> np.ndarray:
    """Vectorized int64 grouped ternary GEMM returning `(batch, n_rows)`, 0-ULP exact."""
    if rows < 1:
        raise ValueError(f"[setun/ref/ops.py:tile_gemm_fast] expected rows >= 1, got {rows}.")
    if lanes < 1 or group_size < lanes or group_size % lanes != 0:
        raise ValueError(
            f"[setun/ref/ops.py:tile_gemm_fast] group_size ({group_size}) must be a multiple "
            f"of lanes ({lanes})."
        )
    if not (0 <= shift <= 30):
        raise ValueError(
            f"[setun/ref/ops.py:tile_gemm_fast] expected shift in [0, 30], got {shift}."
        )
    w = np.asarray(weights, dtype=np.int8)
    x = np.asarray(activations, dtype=np.int16)
    s = np.asarray(scales, dtype=np.int64)
    if w.ndim != 2 or w.shape[0] < 1 or w.shape[1] < 1:
        raise ValueError(f"[setun/ref/ops.py:tile_gemm_fast] invalid weight shape {w.shape}.")
    n_rows, k_cols = w.shape
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != k_cols:
        raise ValueError(f"[setun/ref/ops.py:tile_gemm_fast] activation mismatch {x.shape}.")
    if np.any((x < -128) | (x > 127)):
        raise ValueError("[setun/ref/ops.py:tile_gemm_fast] activations out of int8 range.")
    n_groups = (k_cols + group_size - 1) // group_size
    if s.ndim != 2 or s.shape != (n_rows, n_groups) or np.any((s < 0) | (s > 0xFFFF)):
        raise ValueError("[setun/ref/ops.py:tile_gemm_fast] invalid uint16 group scales.")

    bsz = x.shape[0]
    if k_cols <= 65536 and bool(np.all(s == s[:, :1])):
        x_f32 = np.ascontiguousarray(x, dtype=np.float32)
        dot_i64 = np.empty((bsz, n_rows), dtype=np.int64)
        for r0 in range(0, n_rows, 1024):
            r1 = min(r0 + 1024, n_rows)
            dot_i64[:, r0:r1] = (x_f32 @ w[r0:r1].astype(np.float32).T).astype(np.int64)
        row_acc = dot_i64 * s[None, :, 0]
        if shift == 0:
            return row_acc
        return (row_acc + np.int64(1 << (shift - 1))) >> np.int64(shift)

    k_pad = n_groups * group_size
    if k_pad != k_cols:
        w_pad = np.zeros((n_rows, k_pad), dtype=np.int16)
        x_pad = np.zeros((bsz, k_pad), dtype=np.int16)
        w_pad[:, :k_cols] = w
        x_pad[:, :k_cols] = x
    else:
        w_pad = w.astype(np.int16)
        x_pad = x

    w_grp = w_pad.reshape(n_rows, n_groups, group_size)
    x_grp = x_pad.reshape(bsz, n_groups, group_size)
    p_g = np.einsum("rgk,bgk->brg", w_grp, x_grp, dtype=np.int64)
    row_acc = np.sum(p_g * s[None, :, :], axis=2, dtype=np.int64)
    if shift == 0:
        return row_acc
    return (row_acc + np.int64(1 << (shift - 1))) >> np.int64(shift)
