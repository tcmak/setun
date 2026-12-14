"""Golden integer & FP32 reference M1 decoder for TTAPE-extended v1.0 (Track A, Task 1.5b)."""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from setun.ref.format import (
    FP32_AUX_REC_STRUCT,
    MAGIC,
    TAG_FP32_AUX,
    TAG_MANIFEST,
    PackedTernaryTensor,
    TtapeValidationError,
    _audit_ttape,
    load_ttape_layers,
    unpack_ternary_tensor,
)
from setun.ref.ops import (
    apply_rope_ref,
    build_rope_cache,
    greedy_argmax,
    quantize_dynamic_int8,
    relu2_glu_ref,
    rmsnorm_ref,
    softmax_ref,
    subln_ref,
    swiglu_ref,
    tile_gemm_fast,
    tile_gemv_fast,
)

TraceHook = Callable[[str, np.ndarray], None]
GemvHook = Callable[[int, str, PackedTernaryTensor, np.ndarray], np.ndarray]
GemmHook = Callable[[int, str, PackedTernaryTensor, np.ndarray], np.ndarray]

PROJ_ORDER = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class M1Config:
    """Architectural configuration parsed from an m1_hf TTAPE v1.0 manifest."""

    model_type: str
    n_layers: int
    d_model: int
    ffn_dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab_size: int
    max_seq_len: int
    rms_eps: float
    rope_theta: float
    hidden_act: str
    tie_word_embeddings: bool
    group_size: int
    scale_mode: str
    lanes: int = 64


@dataclass(frozen=True)
class M1LayerWeights:
    """Single transformer block weights (norms + packed ternary projections + SubLN/QK-norm)."""

    attn_norm: np.ndarray
    ffn_norm: np.ndarray
    q_proj: PackedTernaryTensor
    k_proj: PackedTernaryTensor
    v_proj: PackedTernaryTensor
    o_proj: PackedTernaryTensor
    gate_proj: PackedTernaryTensor
    up_proj: PackedTernaryTensor
    down_proj: PackedTernaryTensor
    proj_scales: dict[str, float]
    q_norm: np.ndarray | None = None
    k_norm: np.ndarray | None = None
    attn_sub_norm: np.ndarray | None = None
    ffn_sub_norm: np.ndarray | None = None


@dataclass(frozen=True)
class M1Model:
    """Loaded M1 transformer model ready for golden integer, FP32, or hybrid execution."""

    config: M1Config
    tok_embeddings: np.ndarray
    final_norm: np.ndarray
    lm_head: np.ndarray | None
    layers: list[M1LayerWeights]
    rope_cos: np.ndarray
    rope_sin: np.ndarray
    unpacked_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, int]] = field(
        default_factory=dict, repr=False, compare=False
    )


@dataclass
class M1KVCache:
    """Pre-allocated FP32 key/value cache across `n_layers` and `max_seq_len`."""

    k_cache: np.ndarray
    v_cache: np.ndarray

    @classmethod
    def empty(cls, config: M1Config) -> M1KVCache:
        shape = (config.n_layers, config.max_seq_len, config.n_kv_heads, config.head_dim)
        return cls(
            k_cache=np.zeros(shape, dtype=np.float32),
            v_cache=np.zeros(shape, dtype=np.float32),
        )


def deserialize_m1_ttape(blob: bytes, *, rope_dtype: str = "fp32") -> M1Model:
    """Validate and decode an m1_hf TTAPE-extended v1.0 container into an M1Model."""
    code, msg, off, sec_map = _audit_ttape(blob, reader_profile="extended")
    if code != "TTAPE_OK" or sec_map is None:
        raise TtapeValidationError(code, msg, byte_offset=off)

    m_buf = sec_map[TAG_MANIFEST]
    m_off = 0
    m_fields: list[bytes] = []
    for _ in range(5):
        (flen,) = struct.unpack_from("<H", m_buf, m_off)
        m_off += 2
        m_fields.append(bytes(m_buf[m_off : m_off + flen]))
        m_off += flen

    qp = json.loads(m_fields[3].decode("utf-8"))
    if qp.get("arch") != "m1_hf":
        raise ValueError(
            f"[setun.ref.m1:deserialize_m1_ttape] expected arch='m1_hf', got {qp.get('arch')!r}."
        )

    grp = int(qp["group_size"])
    cfg = M1Config(
        model_type=str(qp["model_type"]),
        n_layers=int(qp["n_layers"]),
        d_model=int(qp["d_model"]),
        ffn_dim=int(qp["ffn_dim"]),
        n_heads=int(qp["n_heads"]),
        n_kv_heads=int(qp["n_kv_heads"]),
        head_dim=int(qp["head_dim"]),
        vocab_size=int(qp["vocab_size"]),
        max_seq_len=int(qp["max_seq_len"]),
        rms_eps=float(qp["rms_eps"]),
        rope_theta=float(qp["rope_theta"]),
        hidden_act=str(qp["hidden_act"]),
        tie_word_embeddings=bool(qp["tie_word_embeddings"]),
        group_size=grp,
        scale_mode=str(qp["scale_mode"]),
        lanes=min(64, grp),
    )

    aux_buf = sec_map[TAG_FP32_AUX]
    aux_count, _ = struct.unpack_from("<HH", aux_buf, 0)
    aux_off = 4
    aux_layout = qp["aux_layout"]
    named_aux: dict[str, np.ndarray] = {}
    emb_shards: list[np.ndarray] = []
    lm_shards: list[np.ndarray] = []

    for idx in range(aux_count):
        _lidx, _role, _rsvd, elem_count = FP32_AUX_REC_STRUCT.unpack_from(aux_buf, aux_off)
        aux_off += FP32_AUX_REC_STRUCT.size
        meta = aux_layout[idx]
        shape = tuple(int(d) for d in meta["shape"])
        arr = (
            np.frombuffer(aux_buf, dtype="<f4", count=elem_count, offset=aux_off)
            .astype(np.float32)
            .reshape(shape)
            .copy()
        )
        aux_off += elem_count * 4
        name = str(meta["name"])
        if name.startswith("tok_embeddings["):
            emb_shards.append(arr)
        elif name.startswith("lm_head["):
            lm_shards.append(arr)
        else:
            named_aux[name] = arr

    tok_embeddings = np.concatenate(emb_shards, axis=0)
    lm_head = np.concatenate(lm_shards, axis=0) if lm_shards else None
    dense_list = load_ttape_layers(blob, reader_profile="extended", _prevalidated_sections=sec_map)
    all_scales: dict[str, float] = {k: float(v) for k, v in qp["proj_scales"].items()}

    layers: list[M1LayerWeights] = []
    for b_idx in range(cfg.n_layers):
        base = 7 * b_idx
        p = f"layers.{b_idx}"
        p_scales = {pname: all_scales[f"{p}.{pname}"] for pname in PROJ_ORDER}
        layers.append(
            M1LayerWeights(
                attn_norm=named_aux[f"{p}.attn_norm"],
                ffn_norm=named_aux[f"{p}.ffn_norm"],
                q_proj=dense_list[base + 0],
                k_proj=dense_list[base + 1],
                v_proj=dense_list[base + 2],
                o_proj=dense_list[base + 3],
                gate_proj=dense_list[base + 4],
                up_proj=dense_list[base + 5],
                down_proj=dense_list[base + 6],
                proj_scales=p_scales,
                q_norm=named_aux.get(f"{p}.q_norm"),
                k_norm=named_aux.get(f"{p}.k_norm"),
                attn_sub_norm=named_aux.get(f"{p}.attn_sub_norm"),
                ffn_sub_norm=named_aux.get(f"{p}.ffn_sub_norm"),
            )
        )

    rope_cos, rope_sin = build_rope_cache(
        cfg.max_seq_len, cfg.head_dim, theta=cfg.rope_theta, dtype=rope_dtype
    )
    return M1Model(
        config=cfg,
        tok_embeddings=tok_embeddings,
        final_norm=named_aux["final_norm"],
        lm_head=lm_head,
        layers=layers,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
    )


def load_m1_model(source: Path | str | bytes, *, rope_dtype: str = "fp32") -> M1Model:
    """Load an M1Model from a TTAPE-extended v1.0 file path or raw byte buffer."""
    blob = source if isinstance(source, bytes) else Path(source).read_bytes()
    if blob[:4] != MAGIC:
        raise ValueError("[setun.ref.m1:load_m1_model] expected canonical TTAPE v1.0 magic 'TTAP'.")
    return deserialize_m1_ttape(blob, rope_dtype=rope_dtype)


def _get_unpacked(
    cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, int]],
    layer_idx: int,
    proj_name: str,
    packed: PackedTernaryTensor,
) -> tuple[np.ndarray, np.ndarray, int]:
    key = (layer_idx, proj_name)
    entry = cache.get(key)
    if entry is None:
        entry = unpack_ternary_tensor(packed)
        cache[key] = entry
    return entry


def _run_m1_linear(
    cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, int]],
    layer_idx: int,
    proj_name: str,
    packed: PackedTernaryTensor,
    unit_scale: float,
    x_fp32: np.ndarray,
    *,
    mode: str,
    lanes: int,
    gemv_fn: GemvHook | None,
) -> np.ndarray:
    if mode == "integer":
        x_q, act_scale = quantize_dynamic_int8(x_fp32, symmetric=True)
        if act_scale == 0.0 or unit_scale == 0.0:
            return np.zeros(packed.n_rows, dtype=np.float32)
        if gemv_fn is not None:
            acc = gemv_fn(layer_idx, proj_name, packed, x_q)
        else:
            w, s_u16, shift = _get_unpacked(cache, layer_idx, proj_name, packed)
            acc = tile_gemv_fast(
                w, x_q, s_u16, group_size=packed.group_size, lanes=lanes, rows=4, shift=shift
            )
        return (acc.astype(np.float32) * np.float32(act_scale * unit_scale)).astype(np.float32)

    w, s_u16, shift = _get_unpacked(cache, layer_idx, proj_name, packed)
    if bool(np.all(s_u16 == s_u16[:, :1])):
        row_mult = (s_u16[:, 0].astype(np.float32) / float(1 << shift)) * np.float32(unit_scale)
        x_f = x_fp32.astype(np.float32)
        out = np.empty(packed.n_rows, dtype=np.float32)
        for r0 in range(0, packed.n_rows, 1024):
            r1 = min(r0 + 1024, packed.n_rows)
            out[r0:r1] = (w[r0:r1].astype(np.float32) @ x_f) * row_mult[r0:r1]
        return out

    g = packed.group_size
    n_groups = s_u16.shape[1]
    w_pad = np.zeros((packed.n_rows, n_groups * g), dtype=np.float32)
    w_pad[:, : packed.n_cols] = w.astype(np.float32)
    g_mult = s_u16.astype(np.float32) / float(1 << shift)
    w_deq = (w_pad.reshape(packed.n_rows, n_groups, g) * g_mult[..., None]).reshape(
        packed.n_rows, n_groups * g
    )[:, : packed.n_cols] * np.float32(unit_scale)
    return (w_deq @ x_fp32.astype(np.float32)).astype(np.float32)


def _emit(trace_hook: TraceHook | None, name: str, arr: np.ndarray) -> None:
    if trace_hook is not None:
        trace_hook(name, arr)


def forward_m1_token(
    model: M1Model,
    token_id: int,
    pos: int,
    kv_cache: M1KVCache,
    *,
    mode: str = "integer",
    trace_hook: TraceHook | None = None,
    gemv_fn: GemvHook | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Execute one autoregressive decode token step returning `(logits_fp32, final_hidden_fp32)`."""
    cfg = model.config
    if mode not in ("integer", "fp32"):
        raise ValueError(
            f"[setun.ref.m1:forward_m1_token] mode must be 'integer' or 'fp32', got {mode!r}."
        )
    if not (0 <= token_id < cfg.vocab_size):
        raise ValueError(
            f"[setun.ref.m1:forward_m1_token] token_id={token_id} out of [0, {cfg.vocab_size})."
        )
    if not (0 <= pos < cfg.max_seq_len):
        raise ValueError(
            f"[setun.ref.m1:forward_m1_token] pos={pos} exceeds max_seq_len={cfg.max_seq_len}."
        )
    if cfg.hidden_act not in ("silu", "relu2", "squared_relu"):
        raise ValueError(
            f"[setun.ref.m1:forward_m1_token] unsupported hidden_act={cfg.hidden_act!r}."
        )

    h = model.tok_embeddings[token_id].astype(np.float32).copy()
    _emit(trace_hook, "embed", h)

    kv_rep = cfg.n_heads // cfg.n_kv_heads
    attn_scale = np.float32(1.0 / math.sqrt(float(cfg.head_dim)))

    for b_idx, ly in enumerate(model.layers):
        p = f"layer.{b_idx}"
        h_norm = rmsnorm_ref(h, ly.attn_norm, eps=cfg.rms_eps)
        _emit(trace_hook, f"{p}.attn_norm", h_norm)

        q = _run_m1_linear(
            model.unpacked_cache,
            b_idx,
            "q_proj",
            ly.q_proj,
            ly.proj_scales["q_proj"],
            h_norm,
            mode=mode,
            lanes=cfg.lanes,
            gemv_fn=gemv_fn,
        )
        k = _run_m1_linear(
            model.unpacked_cache,
            b_idx,
            "k_proj",
            ly.k_proj,
            ly.proj_scales["k_proj"],
            h_norm,
            mode=mode,
            lanes=cfg.lanes,
            gemv_fn=gemv_fn,
        )
        v = _run_m1_linear(
            model.unpacked_cache,
            b_idx,
            "v_proj",
            ly.v_proj,
            ly.proj_scales["v_proj"],
            h_norm,
            mode=mode,
            lanes=cfg.lanes,
            gemv_fn=gemv_fn,
        )
        _emit(trace_hook, f"{p}.q_proj", q)
        _emit(trace_hook, f"{p}.k_proj", k)
        _emit(trace_hook, f"{p}.v_proj", v)

        q_h = q.reshape(cfg.n_heads, cfg.head_dim)
        k_h = k.reshape(cfg.n_kv_heads, cfg.head_dim)
        v_h = v.reshape(cfg.n_kv_heads, cfg.head_dim)

        if ly.q_norm is not None:
            q_h = rmsnorm_ref(q_h, ly.q_norm, eps=cfg.rms_eps)
            _emit(trace_hook, f"{p}.q_norm", q_h)
        if ly.k_norm is not None:
            k_h = rmsnorm_ref(k_h, ly.k_norm, eps=cfg.rms_eps)
            _emit(trace_hook, f"{p}.k_norm", k_h)

        q_r = apply_rope_ref(q_h, model.rope_cos, model.rope_sin, pos)
        k_r = apply_rope_ref(k_h, model.rope_cos, model.rope_sin, pos)
        _emit(trace_hook, f"{p}.q_rope", q_r)
        _emit(trace_hook, f"{p}.k_rope", k_r)

        kv_cache.k_cache[b_idx, pos] = k_r
        kv_cache.v_cache[b_idx, pos] = v_h

        k_seq = kv_cache.k_cache[b_idx, : pos + 1]  # (T, n_kv, hd)
        v_seq = kv_cache.v_cache[b_idx, : pos + 1]
        if kv_rep > 1:
            k_seq = np.repeat(k_seq, kv_rep, axis=1)
            v_seq = np.repeat(v_seq, kv_rep, axis=1)

        scores = np.einsum("hd,thd->ht", q_r, k_seq, optimize=True) * attn_scale
        probs = softmax_ref(scores, axis=-1, mode="fp32")
        attn_out = (
            np.einsum("ht,thd->hd", probs, v_seq, optimize=True).reshape(-1).astype(np.float32)
        )
        _emit(trace_hook, f"{p}.attn_out", attn_out)

        if ly.attn_sub_norm is not None:
            attn_out = subln_ref(attn_out, ly.attn_sub_norm, eps=cfg.rms_eps)
            _emit(trace_hook, f"{p}.attn_sub_norm", attn_out)

        o_out = _run_m1_linear(
            model.unpacked_cache,
            b_idx,
            "o_proj",
            ly.o_proj,
            ly.proj_scales["o_proj"],
            attn_out,
            mode=mode,
            lanes=cfg.lanes,
            gemv_fn=gemv_fn,
        )
        _emit(trace_hook, f"{p}.o_proj", o_out)
        h = (h + o_out).astype(np.float32)
        _emit(trace_hook, f"{p}.attn_res", h)

        ffn_in = rmsnorm_ref(h, ly.ffn_norm, eps=cfg.rms_eps)
        _emit(trace_hook, f"{p}.ffn_norm", ffn_in)
        gate = _run_m1_linear(
            model.unpacked_cache,
            b_idx,
            "gate_proj",
            ly.gate_proj,
            ly.proj_scales["gate_proj"],
            ffn_in,
            mode=mode,
            lanes=cfg.lanes,
            gemv_fn=gemv_fn,
        )
        up = _run_m1_linear(
            model.unpacked_cache,
            b_idx,
            "up_proj",
            ly.up_proj,
            ly.proj_scales["up_proj"],
            ffn_in,
            mode=mode,
            lanes=cfg.lanes,
            gemv_fn=gemv_fn,
        )
        _emit(trace_hook, f"{p}.gate_proj", gate)
        _emit(trace_hook, f"{p}.up_proj", up)

        ffn_act = swiglu_ref(gate, up) if cfg.hidden_act == "silu" else relu2_glu_ref(gate, up)
        _emit(trace_hook, f"{p}.ffn_act", ffn_act)

        if ly.ffn_sub_norm is not None:
            ffn_act = subln_ref(ffn_act, ly.ffn_sub_norm, eps=cfg.rms_eps)
            _emit(trace_hook, f"{p}.ffn_sub_norm", ffn_act)

        down = _run_m1_linear(
            model.unpacked_cache,
            b_idx,
            "down_proj",
            ly.down_proj,
            ly.proj_scales["down_proj"],
            ffn_act,
            mode=mode,
            lanes=cfg.lanes,
            gemv_fn=gemv_fn,
        )
        _emit(trace_hook, f"{p}.down_proj", down)
        h = (h + down).astype(np.float32)
        _emit(trace_hook, f"{p}.ffn_res", h)

    h_final = rmsnorm_ref(h, model.final_norm, eps=cfg.rms_eps)
    _emit(trace_hook, "final_norm", h_final)
    head_mat = model.tok_embeddings if model.lm_head is None else model.lm_head
    logits = (head_mat @ h_final).astype(np.float32)
    _emit(trace_hook, "logits", logits)
    return logits, h_final


def generate_m1_greedy(
    model: M1Model,
    prompt_tokens: Sequence[int],
    *,
    max_new_tokens: int,
    mode: str = "integer",
    trace_hook: TraceHook | None = None,
    gemv_fn: GemvHook | None = None,
) -> list[int]:
    """Autoregressively decode `max_new_tokens` greedy tokens starting from `prompt_tokens`."""
    if len(prompt_tokens) == 0:
        raise ValueError("[setun.ref.m1:generate_m1_greedy] expected non-empty prompt_tokens.")
    kv = M1KVCache.empty(model.config)
    seq = [int(t) for t in prompt_tokens]
    logits = np.empty(0, dtype=np.float32)
    for pos, tok in enumerate(seq):
        logits, _ = forward_m1_token(
            model, tok, pos, kv, mode=mode, trace_hook=trace_hook, gemv_fn=gemv_fn
        )
    for step in range(max_new_tokens):
        nxt = greedy_argmax(logits)
        seq.append(nxt)
        if step + 1 < max_new_tokens:
            logits, _ = forward_m1_token(
                model, nxt, len(seq) - 1, kv, mode=mode, trace_hook=trace_hook, gemv_fn=gemv_fn
            )
    return seq


def evaluate_m1_perplexity_and_agreement(
    model: M1Model,
    token_ids: Sequence[int],
) -> dict[str, float]:
    """Evaluate integer vs. FP32 perplexity delta (%) and top-1 next-token agreement (Task 1.5)."""
    if len(token_ids) < 2:
        raise ValueError(
            "[setun.ref.m1:evaluate_m1_perplexity_and_agreement] need at least 2 tokens."
        )
    kv_int = M1KVCache.empty(model.config)
    kv_fp = M1KVCache.empty(model.config)
    nll_int = 0.0
    nll_fp = 0.0
    agree = 0
    n_pred = len(token_ids) - 1

    for pos in range(n_pred):
        tok = int(token_ids[pos])
        target = int(token_ids[pos + 1])
        li, _ = forward_m1_token(model, tok, pos, kv_int, mode="integer")
        lf, _ = forward_m1_token(model, tok, pos, kv_fp, mode="fp32")
        pi = softmax_ref(li, mode="fp32")
        pf = softmax_ref(lf, mode="fp32")
        nll_int -= math.log(max(float(pi[target]), 1e-12))
        nll_fp -= math.log(max(float(pf[target]), 1e-12))
        if greedy_argmax(li) == greedy_argmax(lf):
            agree += 1

    ppl_int = math.exp(nll_int / float(n_pred))
    ppl_fp = math.exp(nll_fp / float(n_pred))
    rel_pct = ((ppl_int - ppl_fp) / ppl_fp) * 100.0
    return {
        "ppl_integer": ppl_int,
        "ppl_fp32": ppl_fp,
        "ppl_rel_delta_pct": rel_pct,
        "top1_agreement": agree / float(n_pred),
    }


def _run_m1_linear_batch(
    unpacked_cache: dict[object, object],
    layer_idx: int,
    proj_name: str,
    packed: PackedTernaryTensor,
    weight_unit_scale: float,
    x_2d: np.ndarray,
    *,
    mode: str,
    lanes: int,
    gemm_fn: GemmHook | None = None,
) -> np.ndarray:
    bsz = x_2d.shape[0]
    if mode == "fp32":
        return np.stack(
            [
                _run_m1_linear(
                    unpacked_cache,
                    layer_idx,
                    proj_name,
                    packed,
                    weight_unit_scale,
                    x_2d[b],
                    mode="fp32",
                    lanes=lanes,
                    gemv_fn=None,
                )
                for b in range(bsz)
            ],
            axis=0,
        )

    q_pairs = [quantize_dynamic_int8(x_2d[b], symmetric=True) for b in range(bsz)]
    act_scales = [p[1] for p in q_pairs]
    if all(sc == 0.0 for sc in act_scales):
        return np.zeros((bsz, packed.n_rows), dtype=np.float32)

    x_q_2d = np.stack([p[0] for p in q_pairs], axis=0)
    if gemm_fn is not None:
        y_i64_2d = gemm_fn(layer_idx, proj_name, packed, x_q_2d)
    else:
        w_unp, s_unp, _ = _get_unpacked(unpacked_cache, layer_idx, proj_name, packed)  # type: ignore[arg-type]
        y_i64_2d = tile_gemm_fast(
            w_unp,
            x_q_2d,
            s_unp,
            group_size=packed.group_size,
            lanes=lanes,
            rows=4,
            shift=packed.shift,
        )

    out = np.zeros((bsz, packed.n_rows), dtype=np.float32)
    for b in range(bsz):
        if act_scales[b] != 0.0:
            out[b] = (
                y_i64_2d[b].astype(np.float32) * np.float32(act_scales[b] * weight_unit_scale)
            ).astype(np.float32)
    return out


def forward_m1_prefill(
    model: M1Model,
    token_ids: Sequence[int],
    start_pos: int,
    kv_cache: M1KVCache,
    *,
    mode: str = "integer",
    batch_size: int = 16,
    return_all_logits: bool = False,
    gemm_fn: GemmHook | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched M1 prompt prefill, 0-ULP bit-identical to sequential `forward_m1_token`."""
    cfg = model.config
    if mode not in ("integer", "fp32"):
        raise ValueError(
            f"[setun.ref.m1:forward_m1_prefill] mode must be 'integer' or 'fp32', got {mode!r}."
        )
    toks = [int(t) for t in token_ids]
    if not toks:
        raise ValueError("[setun.ref.m1:forward_m1_prefill] token_ids must be non-empty.")
    if batch_size < 1:
        raise ValueError(
            f"[setun.ref.m1:forward_m1_prefill] batch_size must be >= 1, got {batch_size}."
        )
    if start_pos < 0 or start_pos + len(toks) > cfg.max_seq_len:
        raise ValueError(
            f"[setun.ref.m1:forward_m1_prefill] span [{start_pos}, {start_pos + len(toks)}) "
            f"exceeds max_seq_len={cfg.max_seq_len}."
        )
    for tid in toks:
        if not (0 <= tid < cfg.vocab_size):
            raise ValueError(
                f"[setun.ref.m1:forward_m1_prefill] token_id={tid} out of [0, {cfg.vocab_size})."
            )

    kv_rep = cfg.n_heads // cfg.n_kv_heads
    attn_scale = np.float32(1.0 / math.sqrt(float(cfg.head_dim)))
    head_mat = model.tok_embeddings if model.lm_head is None else model.lm_head

    all_logits: list[np.ndarray] = []
    last_hidden = np.empty(0, dtype=np.float32)
    last_logits = np.empty(0, dtype=np.float32)

    for c0 in range(0, len(toks), batch_size):
        chunk = toks[c0 : c0 + batch_size]
        bsz = len(chunk)
        h_b = [model.tok_embeddings[tid].astype(np.float32).copy() for tid in chunk]

        for b_idx, ly in enumerate(model.layers):
            h_norm_2d = np.stack(
                [rmsnorm_ref(h_b[t], ly.attn_norm, eps=cfg.rms_eps) for t in range(bsz)],
                axis=0,
            )
            q_2d = _run_m1_linear_batch(
                model.unpacked_cache,
                b_idx,
                "q_proj",
                ly.q_proj,
                ly.proj_scales["q_proj"],
                h_norm_2d,
                mode=mode,
                lanes=cfg.lanes,
                gemm_fn=gemm_fn,
            )
            k_2d = _run_m1_linear_batch(
                model.unpacked_cache,
                b_idx,
                "k_proj",
                ly.k_proj,
                ly.proj_scales["k_proj"],
                h_norm_2d,
                mode=mode,
                lanes=cfg.lanes,
                gemm_fn=gemm_fn,
            )
            v_2d = _run_m1_linear_batch(
                model.unpacked_cache,
                b_idx,
                "v_proj",
                ly.v_proj,
                ly.proj_scales["v_proj"],
                h_norm_2d,
                mode=mode,
                lanes=cfg.lanes,
                gemm_fn=gemm_fn,
            )

            attn_outs: list[np.ndarray] = []
            for t in range(bsz):
                pos = start_pos + c0 + t
                q_h = q_2d[t].reshape(cfg.n_heads, cfg.head_dim)
                k_h = k_2d[t].reshape(cfg.n_kv_heads, cfg.head_dim)
                v_h = v_2d[t].reshape(cfg.n_kv_heads, cfg.head_dim)
                if ly.q_norm is not None:
                    q_h = rmsnorm_ref(q_h, ly.q_norm, eps=cfg.rms_eps)
                if ly.k_norm is not None:
                    k_h = rmsnorm_ref(k_h, ly.k_norm, eps=cfg.rms_eps)
                q_r = apply_rope_ref(q_h, model.rope_cos, model.rope_sin, pos)
                k_r = apply_rope_ref(k_h, model.rope_cos, model.rope_sin, pos)
                kv_cache.k_cache[b_idx, pos] = k_r
                kv_cache.v_cache[b_idx, pos] = v_h

                k_seq = kv_cache.k_cache[b_idx, : pos + 1]
                v_seq = kv_cache.v_cache[b_idx, : pos + 1]
                if kv_rep > 1:
                    k_seq = np.repeat(k_seq, kv_rep, axis=1)
                    v_seq = np.repeat(v_seq, kv_rep, axis=1)
                scores = np.einsum("hd,thd->ht", q_r, k_seq, optimize=True) * attn_scale
                probs = softmax_ref(scores, axis=-1, mode="fp32")
                a_out = (
                    np.einsum("ht,thd->hd", probs, v_seq, optimize=True)
                    .reshape(-1)
                    .astype(np.float32)
                )
                if ly.attn_sub_norm is not None:
                    a_out = subln_ref(a_out, ly.attn_sub_norm, eps=cfg.rms_eps)
                attn_outs.append(a_out)

            o_2d = _run_m1_linear_batch(
                model.unpacked_cache,
                b_idx,
                "o_proj",
                ly.o_proj,
                ly.proj_scales["o_proj"],
                np.stack(attn_outs, axis=0),
                mode=mode,
                lanes=cfg.lanes,
                gemm_fn=gemm_fn,
            )
            h_b = [(h_b[t] + o_2d[t]).astype(np.float32) for t in range(bsz)]

            ffn_in_2d = np.stack(
                [rmsnorm_ref(h_b[t], ly.ffn_norm, eps=cfg.rms_eps) for t in range(bsz)],
                axis=0,
            )
            gate_2d = _run_m1_linear_batch(
                model.unpacked_cache,
                b_idx,
                "gate_proj",
                ly.gate_proj,
                ly.proj_scales["gate_proj"],
                ffn_in_2d,
                mode=mode,
                lanes=cfg.lanes,
                gemm_fn=gemm_fn,
            )
            up_2d = _run_m1_linear_batch(
                model.unpacked_cache,
                b_idx,
                "up_proj",
                ly.up_proj,
                ly.proj_scales["up_proj"],
                ffn_in_2d,
                mode=mode,
                lanes=cfg.lanes,
                gemm_fn=gemm_fn,
            )

            ffn_acts: list[np.ndarray] = []
            for t in range(bsz):
                fa = (
                    swiglu_ref(gate_2d[t], up_2d[t])
                    if cfg.hidden_act == "silu"
                    else relu2_glu_ref(gate_2d[t], up_2d[t])
                )
                if ly.ffn_sub_norm is not None:
                    fa = subln_ref(fa, ly.ffn_sub_norm, eps=cfg.rms_eps)
                ffn_acts.append(fa)

            down_2d = _run_m1_linear_batch(
                model.unpacked_cache,
                b_idx,
                "down_proj",
                ly.down_proj,
                ly.proj_scales["down_proj"],
                np.stack(ffn_acts, axis=0),
                mode=mode,
                lanes=cfg.lanes,
                gemm_fn=gemm_fn,
            )
            h_b = [(h_b[t] + down_2d[t]).astype(np.float32) for t in range(bsz)]

        if return_all_logits:
            for t in range(bsz):
                hf = rmsnorm_ref(h_b[t], model.final_norm, eps=cfg.rms_eps)
                lg = (head_mat @ hf).astype(np.float32)
                all_logits.append(lg)
                last_hidden = hf
                last_logits = lg
        elif c0 + bsz == len(toks):
            last_hidden = rmsnorm_ref(h_b[-1], model.final_norm, eps=cfg.rms_eps)
            last_logits = (head_mat @ last_hidden).astype(np.float32)

    if return_all_logits:
        return np.stack(all_logits, axis=0), last_hidden
    return last_logits, last_hidden
