"""Task 1.8: Activation-precision study on M1 (static/dynamic int8 vs FP16 passthrough)."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from setun.ref.m1 import M1KVCache, M1Model, _get_unpacked, forward_m1_token, load_m1_model
from setun.ref.ops import (
    apply_rope_ref,
    greedy_argmax,
    quantize_dynamic_int8,
    relu2_glu_ref,
    rmsnorm_ref,
    softmax_ref,
    subln_ref,
    swiglu_ref,
    tile_gemv_fast,
)

ACTIVATION_MODES: tuple[str, ...] = (
    "static_int8",
    "dynamic_per_token_int8",
    "dynamic_per_group_int8",
    "fp16_passthrough",
)

MODE_HW_SPECS: dict[str, dict[str, int | float | str]] = {
    "static_int8": {
        "label": "Static calibrated int8 (per-projection amax)",
        "group_accum_bits": 16,
        "row_accum_bits": 32,
        "est_luts_per_mac": 40.5,
    },
    "dynamic_per_token_int8": {
        "label": "Dynamic per-token int8 (ADR-002 baseline)",
        "group_accum_bits": 16,
        "row_accum_bits": 32,
        "est_luts_per_mac": 41.8,
    },
    "dynamic_per_group_int8": {
        "label": "Dynamic per-group int8 (block-scaled G=128)",
        "group_accum_bits": 16,
        "row_accum_bits": 48,
        "est_luts_per_mac": 58.4,
    },
    "fp16_passthrough": {
        "label": "FP16 passthrough (FP16 act, FP32 adder tree)",
        "group_accum_bits": 32,
        "row_accum_bits": 32,
        "est_luts_per_mac": 185.0,
    },
}


def _linear_act_mode(
    model: M1Model,
    b_idx: int,
    proj_name: str,
    packed,
    unit_scale: float,
    x_fp32: np.ndarray,
    *,
    act_mode: str,
    static_scales: dict[tuple[int, str], float] | None,
    calib_sink: dict[tuple[int, str], float] | None = None,
) -> np.ndarray:
    if calib_sink is not None:
        key = (b_idx, proj_name)
        s_obs = float(np.max(np.abs(x_fp32))) / 127.0
        calib_sink[key] = max(calib_sink.get(key, 0.0), s_obs)

    w, s_u16, shift = _get_unpacked(model.unpacked_cache, b_idx, proj_name, packed)

    if act_mode == "dynamic_per_token_int8":
        x_q, act_s = quantize_dynamic_int8(x_fp32, symmetric=True)
        if act_s == 0.0 or unit_scale == 0.0:
            return np.zeros(packed.n_rows, dtype=np.float32)
        acc = tile_gemv_fast(
            w, x_q, s_u16, group_size=packed.group_size, lanes=model.config.lanes, shift=shift
        )
        return (acc.astype(np.float32) * np.float32(act_s * unit_scale)).astype(np.float32)

    if act_mode == "static_int8":
        s_map = static_scales or {}
        act_s = s_map.get((b_idx, proj_name), float(np.max(np.abs(x_fp32))) / 127.0)
        if act_s <= 0.0 or unit_scale == 0.0:
            return np.zeros(packed.n_rows, dtype=np.float32)
        x_q = np.clip(np.rint(x_fp32 / act_s), -127, 127).astype(np.int8)
        acc = tile_gemv_fast(
            w, x_q, s_u16, group_size=packed.group_size, lanes=model.config.lanes, shift=shift
        )
        return (acc.astype(np.float32) * np.float32(act_s * unit_scale)).astype(np.float32)

    if act_mode == "dynamic_per_group_int8":
        g = packed.group_size
        n_grp = s_u16.shape[1]
        k_pad = n_grp * g
        x_pad = np.zeros(k_pad, dtype=np.float32)
        x_pad[: packed.n_cols] = x_fp32
        x_grp = x_pad.reshape(n_grp, g)
        amax_g = np.max(np.abs(x_grp), axis=1)
        act_s_g = np.where(amax_g > 0.0, amax_g / 127.0, 1.0).astype(np.float32)
        x_q_grp = np.where(
            amax_g[:, None] > 0.0, np.clip(np.rint(x_grp / act_s_g[:, None]), -127, 127), 0.0
        ).astype(np.float32)

        w_pad = np.zeros((packed.n_rows, k_pad), dtype=np.int8)
        w_pad[:, : packed.n_cols] = w
        w_grp = w_pad.reshape(packed.n_rows, n_grp, g)
        p_g = np.empty((packed.n_rows, n_grp), dtype=np.float32)
        for r0 in range(0, packed.n_rows, 1024):
            r1 = min(r0 + 1024, packed.n_rows)
            p_g[r0:r1] = np.einsum("rgk,gk->rg", w_grp[r0:r1].astype(np.float32), x_q_grp)
        w_mult = (s_u16.astype(np.float32) / float(1 << shift)) * np.float32(unit_scale)
        return np.sum(p_g * w_mult * act_s_g[None, :], axis=1, dtype=np.float32)

    # fp16_passthrough
    x_h = x_fp32.astype(np.float16).astype(np.float32)
    row_mult = (s_u16[:, 0].astype(np.float32) / float(1 << shift)) * np.float32(unit_scale)
    out = np.empty(packed.n_rows, dtype=np.float32)
    for r0 in range(0, packed.n_rows, 1024):
        r1 = min(r0 + 1024, packed.n_rows)
        out[r0:r1] = (w[r0:r1].astype(np.float32) @ x_h) * row_mult[r0:r1]
    return out


def forward_m1_token_act_mode(
    model: M1Model,
    token_id: int,
    pos: int,
    kv_cache: M1KVCache,
    *,
    act_mode: str,
    static_scales: dict[tuple[int, str], float] | None = None,
    calib_sink: dict[tuple[int, str], float] | None = None,
) -> np.ndarray:
    """Run one M1 decode step under `act_mode`, returning FP32 logits."""
    if act_mode not in ACTIVATION_MODES:
        raise ValueError(f"[m1_activation_study] unsupported act_mode={act_mode!r}.")

    cfg = model.config
    h = model.tok_embeddings[token_id].astype(np.float32).copy()
    kv_rep = cfg.n_heads // cfg.n_kv_heads
    attn_scale = np.float32(1.0 / math.sqrt(float(cfg.head_dim)))

    for b_idx, ly in enumerate(model.layers):
        h_n = rmsnorm_ref(h, ly.attn_norm, eps=cfg.rms_eps)
        kw = {"act_mode": act_mode, "static_scales": static_scales, "calib_sink": calib_sink}
        q = _linear_act_mode(model, b_idx, "q_proj", ly.q_proj, ly.proj_scales["q_proj"], h_n, **kw)
        k = _linear_act_mode(model, b_idx, "k_proj", ly.k_proj, ly.proj_scales["k_proj"], h_n, **kw)
        v = _linear_act_mode(model, b_idx, "v_proj", ly.v_proj, ly.proj_scales["v_proj"], h_n, **kw)

        q_h = q.reshape(cfg.n_heads, cfg.head_dim)
        k_h = k.reshape(cfg.n_kv_heads, cfg.head_dim)
        v_h = v.reshape(cfg.n_kv_heads, cfg.head_dim)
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

        probs = softmax_ref(
            np.einsum("hd,thd->ht", q_r, k_seq, optimize=True) * attn_scale, axis=-1
        )
        attn_out = (
            np.einsum("ht,thd->hd", probs, v_seq, optimize=True).reshape(-1).astype(np.float32)
        )
        if ly.attn_sub_norm is not None:
            attn_out = subln_ref(attn_out, ly.attn_sub_norm, eps=cfg.rms_eps)
        o_out = _linear_act_mode(
            model, b_idx, "o_proj", ly.o_proj, ly.proj_scales["o_proj"], attn_out, **kw
        )
        h = (h + o_out).astype(np.float32)

        f_in = rmsnorm_ref(h, ly.ffn_norm, eps=cfg.rms_eps)
        gate = _linear_act_mode(
            model, b_idx, "gate_proj", ly.gate_proj, ly.proj_scales["gate_proj"], f_in, **kw
        )
        up = _linear_act_mode(
            model, b_idx, "up_proj", ly.up_proj, ly.proj_scales["up_proj"], f_in, **kw
        )
        f_act = swiglu_ref(gate, up) if cfg.hidden_act == "silu" else relu2_glu_ref(gate, up)
        if ly.ffn_sub_norm is not None:
            f_act = subln_ref(f_act, ly.ffn_sub_norm, eps=cfg.rms_eps)
        down = _linear_act_mode(
            model, b_idx, "down_proj", ly.down_proj, ly.proj_scales["down_proj"], f_act, **kw
        )
        h = (h + down).astype(np.float32)

    h_final = rmsnorm_ref(h, model.final_norm, eps=cfg.rms_eps)
    head_mat = model.tok_embeddings if model.lm_head is None else model.lm_head
    return (head_mat @ h_final).astype(np.float32)


def run_activation_precision_study(
    model: M1Model,
    sequences: Sequence[Sequence[int]],
    *,
    calib_sequences: Sequence[Sequence[int]] | None = None,
) -> dict[str, object]:
    """Compare static_int8, dynamic_per_token_int8, dynamic_per_group_int8, & fp16_passthrough."""
    if len(sequences) == 0:
        raise ValueError("[m1_activation_study] expected non-empty sequences.")
    for seq in sequences:
        if len(seq) < 2:
            raise ValueError("[m1_activation_study] each sequence needs at least 2 tokens.")

    c_seqs = calib_sequences if calib_sequences is not None else [sequences[0]]
    static_scales: dict[tuple[int, str], float] = {}
    for c_seq in c_seqs:
        kv_c = M1KVCache.empty(model.config)
        for pos in range(len(c_seq) - 1):
            forward_m1_token_act_mode(
                model,
                int(c_seq[pos]),
                pos,
                kv_c,
                act_mode="fp16_passthrough",
                calib_sink=static_scales,
            )

    nll_fp = 0.0
    total_preds = 0
    oracle_top1: list[list[int]] = []
    for seq in sequences:
        kv_fp = M1KVCache.empty(model.config)
        seq_top1: list[int] = []
        for pos in range(len(seq) - 1):
            l_fp, _ = forward_m1_token(model, int(seq[pos]), pos, kv_fp, mode="fp32")
            p_fp = softmax_ref(l_fp, mode="fp32")
            nll_fp -= math.log(max(float(p_fp[int(seq[pos + 1])]), 1e-12))
            seq_top1.append(greedy_argmax(l_fp))
            total_preds += 1
        oracle_top1.append(seq_top1)

    ppl_fp32 = math.exp(nll_fp / float(total_preds))
    rows: list[dict[str, object]] = []

    for mode_name in ACTIVATION_MODES:
        nll_m = 0.0
        agree = 0
        for s_idx, seq in enumerate(sequences):
            kv_m = M1KVCache.empty(model.config)
            for pos in range(len(seq) - 1):
                l_m = forward_m1_token_act_mode(
                    model,
                    int(seq[pos]),
                    pos,
                    kv_m,
                    act_mode=mode_name,
                    static_scales=static_scales,
                )
                p_m = softmax_ref(l_m, mode="fp32")
                nll_m -= math.log(max(float(p_m[int(seq[pos + 1])]), 1e-12))
                if greedy_argmax(l_m) == oracle_top1[s_idx][pos]:
                    agree += 1
        ppl_m = math.exp(nll_m / float(total_preds))
        delta_pct = ((ppl_m - ppl_fp32) / ppl_fp32) * 100.0
        top1_rate = agree / float(total_preds)
        hw = MODE_HW_SPECS[mode_name]
        rows.append(
            {
                "mode": mode_name,
                "label": hw["label"],
                "ppl": round(ppl_m, 4),
                "ppl_rel_delta_pct": round(delta_pct, 4),
                "top1_agreement": round(top1_rate, 4),
                "group_accum_bits": hw["group_accum_bits"],
                "row_accum_bits": hw["row_accum_bits"],
                "est_luts_per_mac": hw["est_luts_per_mac"],
                "passes_gate1": bool(delta_pct <= 2.0 and top1_rate >= 0.95),
            }
        )

    return {
        "total_eval_tokens": total_preds,
        "ppl_fp32": round(ppl_fp32, 4),
        "results": rows,
    }


def render_activation_study_markdown(report: dict[str, object], *, model_label: str) -> str:
    """Render Markdown results table suitable for `docs/NUMERICS.md` §6 (Task 1.8)."""
    lines = [
        f"### Activation-Precision Study Results (`{model_label}`, "
        f"`{report['total_eval_tokens']}` Teacher-Forced Tokens, "
        f"FP32 PPL = `{report['ppl_fp32']}`)",
        "",
        "| Activation Mode | PPL | PPL Delta vs FP32 | Top-1 Agreement | Group / Row Accum "
        "| Est. LUTs / MAC | Gate 1 (`<=+2%`, `>=95%`) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in report["results"]:
        verdict = "PASS" if r["passes_gate1"] else "FAIL"
        lines.append(
            f"| `{r['mode']}` ({r['label']}) | `{r['ppl']:.4f}` | "
            f"`{r['ppl_rel_delta_pct']:+.2f}%` | `{r['top1_agreement'] * 100.0:.2f}%` | "
            f"`{r['group_accum_bits']}b / {r['row_accum_bits']}b` | "
            f"`{r['est_luts_per_mac']:.1f}` | **{verdict}** |"
        )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run Task 1.8 M1 activation-precision study.")
    p.add_argument("--ttape", type=Path, required=True)
    p.add_argument("--sequences-json", type=Path, required=True)
    p.add_argument("--max-seq-tokens", type=int, default=48)
    p.add_argument("--model-label", default="1bitLLM/bitnet_b1_58-large")
    p.add_argument("--json-out", type=Path, required=True)
    p.add_argument("--md-out", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw = json.loads(args.sequences_json.read_text(encoding="utf-8"))
    if "prompts" in raw:
        seqs = [
            (p["prompt_tokens"] + p["fp32_new_tokens"])[: args.max_seq_tokens]
            for p in raw["prompts"]
        ]
    else:
        seqs = [s[: args.max_seq_tokens] for s in raw["sequences"]]
    model = load_m1_model(args.ttape)
    rep = run_activation_precision_study(model, seqs, calib_sequences=[seqs[0]])
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    md = render_activation_study_markdown(rep, model_label=args.model_label)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
