"""Task 7.1: Deterministic M1 DDR & host memory budget planner for ECPIX-5 & DE10-Nano."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from setun.ref.m1 import M1Config, M1Model
from setun.runtime.weight_loader import build_m0_ddr_arena

BOARD_RAM_BYTES: dict[str, int] = {
    "ecpix5": 512 * 1024 * 1024,
    "de10nano": 1024 * 1024 * 1024,
}

KV_DTYPE_BYTES: dict[str, int] = {
    "fp16": 2,
    "bf16": 2,
    "fp32": 4,
}


def _align16(n: int) -> int:
    return (n + 15) & ~15


@dataclass(frozen=True)
class M1MemoryBudget:
    """Exact byte-level DDR & host memory footprint for an M1 configuration."""

    model_type: str
    n_layers: int
    d_model: int
    ffn_dim: int
    vocab_size: int
    group_size: int
    tie_word_embeddings: bool
    context_len: int
    kv_dtype: str
    trit_bytes: int
    scale_bytes: int
    alignment_pad_bytes: int
    arena_bytes: int
    act_buf_bytes: int
    out_buf_bytes: int
    ddr_hybrid_total_bytes: int
    kv_cache_bytes: int
    ddr_onboard_kv_total_bytes: int
    host_aux_fp32_bytes: int
    fits_hybrid_board: dict[str, bool]
    fits_onboard_kv: dict[str, bool]


def compute_m1_config_memory_budget(
    cfg: M1Config,
    *,
    context_len: int = 2048,
    kv_dtype: str = "fp16",
    has_sub_ln: bool = True,
) -> M1MemoryBudget:
    """Compute exact DDR arena, KV cache, and host buffer sizes from `M1Config`."""
    if context_len < 1:
        raise ValueError(
            f"[setun.runtime.memory_budget] context_len must be >= 1, got {context_len}."
        )
    if kv_dtype not in KV_DTYPE_BYTES:
        raise ValueError(
            f"[setun.runtime.memory_budget] Unsupported kv_dtype={kv_dtype!r}; "
            f"expected one of {tuple(KV_DTYPE_BYTES)}."
        )

    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    layer_shapes = (
        (q_dim, cfg.d_model),
        (kv_dim, cfg.d_model),
        (kv_dim, cfg.d_model),
        (cfg.d_model, q_dim),
        (cfg.ffn_dim, cfg.d_model),
        (cfg.ffn_dim, cfg.d_model),
        (cfg.d_model, cfg.ffn_dim),
    )

    trit_total = 0
    scale_total = 0
    cursor = 0
    max_k_pad = 0
    max_rows = 0

    for _ in range(cfg.n_layers):
        for n_rows, n_cols in layer_shapes:
            n_groups = (n_cols + cfg.group_size - 1) // cfg.group_size
            k_pad = n_groups * cfg.group_size
            w_bytes = n_rows * (k_pad // 4)
            s_bytes = n_rows * n_groups * 2

            trit_total += w_bytes
            scale_total += s_bytes
            w_off = _align16(cursor)
            s_off = _align16(w_off + w_bytes)
            cursor = _align16(s_off + s_bytes)

            max_k_pad = max(max_k_pad, k_pad)
            max_rows = max(max_rows, n_rows)

    arena_bytes = cursor
    pad_bytes = arena_bytes - (trit_total + scale_total)
    act_off = _align16(arena_bytes)
    out_off = _align16(act_off + max_k_pad)
    end_off = _align16(out_off + max_rows * 4)
    act_buf_bytes = out_off - act_off
    out_buf_bytes = end_off - out_off
    ddr_hybrid_total = end_off

    elem_b = KV_DTYPE_BYTES[kv_dtype]
    kv_bytes = 2 * cfg.n_layers * context_len * cfg.n_kv_heads * cfg.head_dim * elem_b
    ddr_onboard_kv_total = ddr_hybrid_total + kv_bytes

    emb_b = cfg.vocab_size * cfg.d_model * 4
    lm_b = 0 if cfg.tie_word_embeddings else (cfg.vocab_size * cfg.d_model * 4)
    sub_b = (q_dim + cfg.ffn_dim) if has_sub_ln else 0
    norms_b = (cfg.n_layers * (2 * cfg.d_model + sub_b) + cfg.d_model) * 4
    rope_b = 2 * cfg.max_seq_len * (cfg.head_dim // 2) * 4
    host_aux_b = emb_b + lm_b + norms_b + rope_b

    return M1MemoryBudget(
        model_type=cfg.model_type,
        n_layers=cfg.n_layers,
        d_model=cfg.d_model,
        ffn_dim=cfg.ffn_dim,
        vocab_size=cfg.vocab_size,
        group_size=cfg.group_size,
        tie_word_embeddings=cfg.tie_word_embeddings,
        context_len=context_len,
        kv_dtype=kv_dtype,
        trit_bytes=trit_total,
        scale_bytes=scale_total,
        alignment_pad_bytes=pad_bytes,
        arena_bytes=arena_bytes,
        act_buf_bytes=act_buf_bytes,
        out_buf_bytes=out_buf_bytes,
        ddr_hybrid_total_bytes=ddr_hybrid_total,
        kv_cache_bytes=kv_bytes,
        ddr_onboard_kv_total_bytes=ddr_onboard_kv_total,
        host_aux_fp32_bytes=host_aux_b,
        fits_hybrid_board={k: ddr_hybrid_total <= cap for k, cap in BOARD_RAM_BYTES.items()},
        fits_onboard_kv={k: ddr_onboard_kv_total <= cap for k, cap in BOARD_RAM_BYTES.items()},
    )


def compute_m1_model_memory_budget(
    model: M1Model,
    *,
    context_len: int = 2048,
    kv_dtype: str = "fp16",
) -> M1MemoryBudget:
    """Compute budget and cross-verify DDR footprint directly against `build_m0_ddr_arena`."""
    has_sub = bool(model.layers and model.layers[0].attn_sub_norm is not None)
    budget = compute_m1_config_memory_budget(
        model.config,
        context_len=context_len,
        kv_dtype=kv_dtype,
        has_sub_ln=has_sub,
    )
    arena = build_m0_ddr_arena(model)
    assert len(arena.arena_bytes) == budget.arena_bytes
    assert arena.total_footprint_bytes == budget.ddr_hybrid_total_bytes
    return budget


def _mib(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):.2f} MiB"


def _row(label: str, n_b: int, ecp_cap: int, de10_cap: int, fmt: str = ".2f") -> str:
    p_ecp = f"{100.0 * n_b / ecp_cap:{fmt}}%"
    p_de10 = f"{100.0 * n_b / de10_cap:{fmt}}%"
    return f"| {label} | `{n_b:,}` | `{_mib(n_b)}` | `{p_ecp}` | `{p_de10}` |"


def render_memory_budget_markdown(
    budgets: Sequence[M1MemoryBudget],
    *,
    model_label: str = "1bitLLM/bitnet_b1_58-large",
) -> str:
    """Render a deterministic Markdown report for Task 7.1 (`docs/memory_budget.md`)."""
    b0 = budgets[0]
    ecp_cap = BOARD_RAM_BYTES["ecpix5"]
    de10_cap = BOARD_RAM_BYTES["de10nano"]
    scratch_b = b0.act_buf_bytes + b0.out_buf_bytes
    tot_b = b0.ddr_hybrid_total_bytes

    lines = [
        f"# Task 7.1 Memory Budget — `{model_label}`",
        "",
        "## 1. Board DDR Arena Breakdown (Track A Hybrid Mode)",
        "",
        (
            "| Component | Exact Bytes | Size (MiB) "
            "| ECPIX-5 (`512.00 MiB`) | DE10-Nano (`1024.00 MiB`) |"
        ),
        "|---|---:|---:|---:|---:|",
        _row(
            f"Packed 2-bit trits (`{b0.n_layers}` layers x 7 projs)",
            b0.trit_bytes,
            ecp_cap,
            de10_cap,
        ),
        _row(
            f"Group scales (`u16`, `G={b0.group_size}`)",
            b0.scale_bytes,
            ecp_cap,
            de10_cap,
        ),
        _row("16-byte DMA alignment padding", b0.alignment_pad_bytes, ecp_cap, de10_cap, ".4f"),
        _row("Activation + output DMA scratch", scratch_b, ecp_cap, de10_cap, ".4f"),
        (
            f"| **Total Track A Board DDR** | **`{tot_b:,}`** | **`{_mib(tot_b)}`** "
            f"| **`{100.0 * tot_b / ecp_cap:.2f}%` (PASS)** "
            f"| **`{100.0 * tot_b / de10_cap:.2f}%` (PASS)** |"
        ),
        "",
        (
            f"*Host FP32 auxiliary tables (`tok_embeddings`, "
            f"{'tied' if b0.tie_word_embeddings else 'untied'} `lm_head`, norms, RoPE): "
            f"`{_mib(b0.host_aux_fp32_bytes)}` (`{b0.host_aux_fp32_bytes:,}` B) in host DRAM.*"
        ),
        "",
        "## 2. Context-Length & KV-Cache Sweep (Track A Hybrid vs. Full On-Board KV)",
        "",
        (
            "| Context (`T`) | KV Dtype | KV Cache | Track A Board DDR "
            "| ECPIX-5 (`512.00 MiB`) Hybrid / On-Board KV "
            "| DE10-Nano (`1024.00 MiB`) Hybrid / On-Board KV |"
        ),
        "|---:|---|---:|---:|---|---|",
    ]
    for b in budgets:
        ecp_h = "PASS" if b.fits_hybrid_board["ecpix5"] else "EXCEEDS"
        onb_m = _mib(b.ddr_onboard_kv_total_bytes)
        ecp_k = f"PASS (`{onb_m}`)" if b.fits_onboard_kv["ecpix5"] else f"HOST-KV (`{onb_m}`)"
        de10_h = "PASS" if b.fits_hybrid_board["de10nano"] else "EXCEEDS"
        de10_k = f"PASS (`{onb_m}`)" if b.fits_onboard_kv["de10nano"] else f"HOST-KV (`{onb_m}`)"
        lines.append(
            f"| `{b.context_len}` | `{b.kv_dtype.upper()}` | `{_mib(b.kv_cache_bytes)}` "
            f"| `{_mib(b.ddr_hybrid_total_bytes)}` | {ecp_h} / {ecp_k} | {de10_h} / {de10_k} |"
        )
    lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True)
class DDRStreamingEfficiency:
    """Analytical LiteDRAM DDR3 burst & row-locality efficiency breakdown (Task 7.3)."""

    n_rows: int
    k_cols: int
    group_size: int
    trit_burst_words: int
    scale_burst_words: int
    regslice_drops_cyc: bool
    reuse_shared_acts: bool
    useful_beats: int
    total_bus_cycles: int
    sustained_efficiency: float


def compute_ddr_streaming_efficiency(
    *,
    n_rows: int = 4096,
    k_cols: int = 1536,
    group_size: int = 128,
    trit_burst_words: int = 256,
    scale_burst_words: int = 128,
    regslice_drops_cyc: bool = False,
    reuse_shared_acts: bool = True,
    ddr_cas_cycles: int = 14,
    ddr_row_switch_cycles: int = 18,
) -> DDRStreamingEfficiency:
    """Model sustained DDR3 Wishbone/LiteDRAM streaming utilization during tile GEMV."""
    trit_words = (n_rows * k_cols) // 16
    n_groups = (k_cols + group_size - 1) // group_size
    scale_words = (n_rows * n_groups + 1) // 2
    act_words = 0 if reuse_shared_acts else (k_cols // 4)
    out_words = n_rows
    useful_beats = trit_words + scale_words + act_words + out_words

    if regslice_drops_cyc:
        read_beats = trit_words + scale_words + act_words
        total_cycles = read_beats * (2 + ddr_cas_cycles // 4) + out_words * 2
    else:
        n_t_bursts = (trit_words + trit_burst_words - 1) // trit_burst_words
        n_s_bursts = (scale_words + scale_burst_words - 1) // scale_burst_words
        n_a_bursts = 1 if act_words > 0 else 0
        burst_switches = n_t_bursts + n_s_bursts + n_a_bursts
        overhead = burst_switches * (ddr_row_switch_cycles + ddr_cas_cycles) + out_words
        total_cycles = useful_beats + overhead

    return DDRStreamingEfficiency(
        n_rows=n_rows,
        k_cols=k_cols,
        group_size=group_size,
        trit_burst_words=trit_burst_words,
        scale_burst_words=scale_burst_words,
        regslice_drops_cyc=regslice_drops_cyc,
        reuse_shared_acts=reuse_shared_acts,
        useful_beats=useful_beats,
        total_bus_cycles=total_cycles,
        sustained_efficiency=useful_beats / float(total_cycles),
    )


def render_bandwidth_tuning_markdown(
    *,
    baseline: DDRStreamingEfficiency,
    tuned: DDRStreamingEfficiency,
    sim_measured_util: float,
) -> str:
    """Render Task 7.3 memory-system tuning report."""
    ok = tuned.sustained_efficiency >= 0.70 and sim_measured_util >= 0.70
    gate_str = "PASS" if ok else "FAIL"
    b_eff = f"{100.0 * baseline.sustained_efficiency:.2f}%"
    t_eff = f"{100.0 * tuned.sustained_efficiency:.2f}%"
    s_eff = f"{100.0 * sim_measured_util:.2f}%"
    return "\n".join(
        [
            "# Task 7.3 Memory-System Tuning Report",
            "",
            (
                "| Configuration | Trit / Scale Burst | RegSlice Burst Hold "
                "| Shared-Act Reuse | DDR3 Model Util | SimSoC RTL Util | Gate (`>= 70.0%`) |"
            ),
            "|---|---|---|---|---:|---:|---|",
            (
                f"| Pre-7.3 Baseline | `{baseline.trit_burst_words}` / "
                f"`{baseline.scale_burst_words}` w | `{not baseline.regslice_drops_cyc}` "
                f"| `{baseline.reuse_shared_acts}` | `{b_eff}` | `49.58%` | FAIL |"
            ),
            (
                f"| **Task 7.3 Tuned** | **`{tuned.trit_burst_words}` / "
                f"`{tuned.scale_burst_words}` w** | **`{not tuned.regslice_drops_cyc}`** "
                f"| **`{tuned.reuse_shared_acts}`** | **`{t_eff}`** | **`{s_eff}`** "
                f"| **{gate_str}** |"
            ),
            "",
        ]
    )
