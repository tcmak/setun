"""Reproducible hardware/sim/ref benchmark harness for `setun bench` (Task 8.3a)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from setun.ref.m0 import KVCache, forward_token, load_m0_model
from setun.ref.m1 import M1KVCache, forward_m1_token, load_m1_model
from setun.runtime.driver import AccelDriver
from setun.runtime.m0_runner import HybridM0Runner, open_m0_backend
from setun.runtime.m1_runner import HybridM1Runner, open_m1_backend, slice_m1_model
from setun.runtime.schedule import M1LaunchSchedule
from setun.runtime.session import argmax_sample
from setun.runtime.weight_loader import (
    is_m1_ttape,
    report_from_ddr_manifest,
    verify_ttape_container,
)

BENCH_SCHEMA_VERSION = "setun.bench.v1"


@dataclass(frozen=True)
class BenchmarkResult:
    """Complete reproducible benchmark record with config_hash and PPL telemetry."""

    schema_version: str
    config_hash: str
    hwconfig_hash: str
    model_hash: str
    git_commit: str
    arena_fnv1a_64: str
    backend: str
    model_arch: str
    model_name: str
    n_layers: int
    clk_freq_hz: float
    prompt_tokens: tuple[int, ...]
    generated_tokens: tuple[int, ...]
    prefill_tokens: int
    decode_tokens: int
    prefill_cycles: int
    decode_cycles: int
    total_cycles: int
    bus_utilization: float
    bytes_moved: int
    mb_per_sec: float
    hw_ttft_ms: float
    hw_prefill_tok_per_s: float
    hw_decode_tok_per_s: float
    wall_ttft_ms: float
    wall_prefill_tok_per_s: float
    wall_decode_tok_per_s: float
    power_watts: float | None
    hw_joules_per_token: float | None
    wall_joules_per_token: float | None
    hw_perplexity: float
    ref_int_perplexity: float
    ref_fp32_perplexity: float
    ppl_vs_ref_fp32_delta: float
    bit_exact_vs_ref_int: bool


def resolve_git_commit(repo_dir: Path | None = None) -> str:
    """Return 12-char git commit hash (with `-dirty` suffix if modified), or `'unknown'`."""
    cwd = Path(__file__).resolve().parents[2] if repo_dir is None else repo_dir
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{rev}-dirty" if dirty else rev
    except Exception:
        return "unknown"


def _sha256_16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _compute_hwconfig_hash(
    drv: AccelDriver,
    *,
    backend: str,
    clk_freq_hz: float,
    hw_max_rows: int | None,
) -> str:
    layout = drv.async_driver.layout
    regs_norm: dict[str, object] = {}
    for k, v in sorted(layout.registers.items()):
        regs_norm[k] = dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v
    payload = {
        "backend": backend,
        "clk_freq_hz": round(float(clk_freq_hz), 3),
        "hw_max_rows": hw_max_rows,
        "main_ram_base": layout.main_ram_base,
        "main_ram_size": layout.main_ram_size,
        "registers": regs_norm,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_16(raw)


def _compute_model_hash(model_bytes: bytes, *, max_layers: int | None) -> str:
    h = hashlib.sha256(model_bytes)
    h.update(f":max_layers={max_layers}".encode())
    return h.hexdigest()[:16]


def _sequence_perplexity(logits_seq: Sequence[np.ndarray], targets: Sequence[int]) -> float:
    """Compute teacher-forced causal perplexity `exp(mean NLL)` in float64."""
    nlls: list[float] = []
    for logits, target in zip(logits_seq, targets, strict=True):
        arr = np.asarray(logits, dtype=np.float64)
        shifted = arr - float(np.max(arr))
        log_z = math.log(float(np.sum(np.exp(shifted))))
        nlls.append(-(float(shifted[int(target)]) - log_z))
    return math.exp(sum(nlls) / len(nlls))


def run_benchmark(
    model_path: Path | str,
    *,
    backend: str = "ref",
    prompt_tokens: Sequence[int] = (1, 2),
    max_new_tokens: int = 4,
    max_layers: int | None = None,
    hw_max_rows: int | None = None,
    clk_freq_hz: float | None = None,
    power_watts: float | None = None,
    schedule: M1LaunchSchedule | Path | str | None = None,
    rand_reset_seed: int | None = None,
    ram_wait_jitter_seed: int = 0,
    board_uri: str | None = None,
    csr_json: Path | None = None,
    verify_weights: bool | None = None,
    ddr_manifest: Path | None = None,
    prefill_batch_size: int = 16,
) -> BenchmarkResult:
    """Execute a single-command prefill + decode + reference-PPL benchmark run."""
    p_path = Path(model_path)
    p_ids = [int(t) for t in prompt_tokens]
    if not p_ids:
        raise ValueError("[setun.runtime.bench] prompt_tokens must be non-empty.")
    if prefill_batch_size < 1:
        raise ValueError(
            f"[setun.runtime.bench] prefill_batch_size must be >= 1, got {prefill_batch_size}."
        )
    if max_new_tokens < 1:
        raise ValueError(
            f"[setun.runtime.bench] max_new_tokens must be >= 1, got {max_new_tokens}."
        )
    if power_watts is not None and power_watts <= 0.0:
        raise ValueError(
            f"[setun.runtime.bench] power_watts must be > 0 when provided, got {power_watts}."
        )

    model_bytes = p_path.read_bytes()
    is_m1 = False
    if p_path.suffix == ".ttape":
        verify_ttape_container(p_path)
        is_m1 = is_m1_ttape(p_path)

    model_hash = _compute_model_hash(model_bytes, max_layers=max_layers)
    git_commit = resolve_git_commit()
    do_verify = (backend == "board") if verify_weights is None else bool(verify_weights)

    hw_logits_seq: list[np.ndarray] = []
    ref_int_logits: list[np.ndarray] = []
    ref_fp32_logits: list[np.ndarray] = []

    if is_m1:
        raw_m1 = load_m1_model(model_bytes)
        eff_m1 = slice_m1_model(raw_m1, max_layers=max_layers)
        preload_bin: Path | None = None
        preload_foot = 0
        if ddr_manifest is not None:
            rep_pre, preload_bin = report_from_ddr_manifest(eff_m1, ddr_manifest)
            preload_foot = rep_pre.total_footprint_bytes

        with open_m1_backend(
            eff_m1,
            backend,
            ram_init=preload_bin if backend in ("ref", "sim") else None,
            extra_footprint_bytes=preload_foot,
            rand_reset_seed=rand_reset_seed,
            ram_wait_jitter_seed=ram_wait_jitter_seed,
            board_uri=board_uri,
            csr_json=csr_json,
        ) as drv:
            runner = HybridM1Runner(
                eff_m1,
                drv,
                hw_max_rows=hw_max_rows,
                clk_freq_hz=clk_freq_hz,
                verify_weights=do_verify,
                ddr_manifest=ddr_manifest,
                schedule=schedule,
            )
            eff_clk = runner.clk_freq_hz
            hw_hash = _compute_hwconfig_hash(
                drv, backend=backend, clk_freq_hz=eff_clk, hw_max_rows=hw_max_rows
            )
            kv_hw = M1KVCache.empty(eff_m1.config)

            c_pf0 = runner.total_cycles
            t_pf0 = time.perf_counter()
            logits = np.empty(0, dtype=np.float32)
            if len(p_ids) > 1 and prefill_batch_size > 1:
                pf_lg_2d, _ = runner.prefill_tokens(
                    p_ids,
                    start_pos=0,
                    kv_cache=kv_hw,
                    batch_size=prefill_batch_size,
                    return_all_logits=True,
                )
                for b_i in range(len(p_ids)):
                    hw_logits_seq.append(pf_lg_2d[b_i].copy())
                logits = pf_lg_2d[-1]
            else:
                for pos, tok in enumerate(p_ids):
                    logits, _ = runner.forward_token(tok, pos=pos, kv_cache=kv_hw)
                    hw_logits_seq.append(logits.copy())
            generated = [argmax_sample(logits)]
            wall_ttft_s = max(time.perf_counter() - t_pf0, 1e-9)
            prefill_cycles = runner.total_cycles - c_pf0

            c_dec0 = runner.total_cycles
            t_dec0 = time.perf_counter()
            pos = len(p_ids)
            for _ in range(1, max_new_tokens):
                logits, _ = runner.forward_token(generated[-1], pos=pos, kv_cache=kv_hw)
                hw_logits_seq.append(logits.copy())
                generated.append(argmax_sample(logits))
                pos += 1
            wall_decode_s = max(time.perf_counter() - t_dec0, 1e-9)
            decode_cycles = runner.total_cycles - c_dec0

            summ = runner.summary(p_ids, generated)
            arena_crc_hex = f"0x{runner.weight_load_report.arena_fnv1a_64:016x}"
            model_arch = "m1_hf"
            model_name = eff_m1.config.model_type
            n_layers = len(eff_m1.layers)

        eval_seq = [*p_ids, *generated]
        kv_int = M1KVCache.empty(eff_m1.config)
        kv_fp = M1KVCache.empty(eff_m1.config)
        for pos, tok in enumerate(eval_seq[:-1]):
            li, _ = forward_m1_token(eff_m1, tok, pos, kv_int, mode="integer")
            lf, _ = forward_m1_token(eff_m1, tok, pos, kv_fp, mode="fp32")
            ref_int_logits.append(li)
            ref_fp32_logits.append(lf)
    else:
        m0_model = load_m0_model(model_bytes)
        with open_m0_backend(
            m0_model,
            backend,
            rand_reset_seed=rand_reset_seed,
            ram_wait_jitter_seed=ram_wait_jitter_seed,
            board_uri=board_uri,
            csr_json=csr_json,
        ) as drv:
            runner0 = HybridM0Runner(
                m0_model, drv, clk_freq_hz=clk_freq_hz, verify_weights=do_verify
            )
            eff_clk = runner0.clk_freq_hz
            hw_hash = _compute_hwconfig_hash(
                drv, backend=backend, clk_freq_hz=eff_clk, hw_max_rows=hw_max_rows
            )
            kv0_hw = KVCache.empty(m0_model.config)

            c_pf0 = runner0.total_cycles
            t_pf0 = time.perf_counter()
            logits = np.empty(0, dtype=np.float32)
            if len(p_ids) > 1 and prefill_batch_size > 1:
                pf0_lg_2d, _ = runner0.prefill_tokens(
                    p_ids,
                    start_pos=0,
                    kv_cache=kv0_hw,
                    batch_size=prefill_batch_size,
                    return_all_logits=True,
                )
                for b_i in range(len(p_ids)):
                    hw_logits_seq.append(pf0_lg_2d[b_i].copy())
                logits = pf0_lg_2d[-1]
            else:
                for pos, tok in enumerate(p_ids):
                    logits, _ = runner0.forward_token(tok, pos=pos, kv_cache=kv0_hw)
                    hw_logits_seq.append(logits.copy())
            generated = [argmax_sample(logits)]
            wall_ttft_s = max(time.perf_counter() - t_pf0, 1e-9)
            prefill_cycles = runner0.total_cycles - c_pf0

            c_dec0 = runner0.total_cycles
            t_dec0 = time.perf_counter()
            pos = len(p_ids)
            for _ in range(1, max_new_tokens):
                logits, _ = runner0.forward_token(generated[-1], pos=pos, kv_cache=kv0_hw)
                hw_logits_seq.append(logits.copy())
                generated.append(argmax_sample(logits))
                pos += 1
            wall_decode_s = max(time.perf_counter() - t_dec0, 1e-9)
            decode_cycles = runner0.total_cycles - c_dec0

            summ = runner0.summary(p_ids, generated)
            arena_crc_hex = f"0x{runner0.weight_load_report.arena_fnv1a_64:016x}"
            model_arch = "m0"
            model_name = m0_model.config.name
            n_layers = len(m0_model.layers)

        eval_seq = [*p_ids, *generated]
        kv0_int = KVCache.empty(m0_model.config)
        kv0_fp = KVCache.empty(m0_model.config)
        for pos, tok in enumerate(eval_seq[:-1]):
            li, _ = forward_token(m0_model, tok, pos, kv0_int, mode="integer")
            lf, _ = forward_token(m0_model, tok, pos, kv0_fp, mode="fp32")
            ref_int_logits.append(li)
            ref_fp32_logits.append(lf)

    cfg_hash = _sha256_16(f"{hw_hash}:{model_hash}:{git_commit}".encode())
    pf_cnt = len(p_ids)
    hw_ttft_s = max(float(prefill_cycles) / eff_clk, 1e-12)
    hw_pf_tps = pf_cnt / hw_ttft_s
    wall_pf_tps = pf_cnt / wall_ttft_s

    dec_steps = max_new_tokens - 1
    if dec_steps > 0:
        hw_dec_tps = dec_steps / max(float(decode_cycles) / eff_clk, 1e-12)
        wall_dec_tps = dec_steps / wall_decode_s
    else:
        hw_dec_tps = hw_pf_tps
        wall_dec_tps = wall_pf_tps

    hw_j_tok = (power_watts / hw_dec_tps) if power_watts is not None else None
    wall_j_tok = (power_watts / wall_dec_tps) if power_watts is not None else None

    targets = eval_seq[1:]
    hw_ppl = _sequence_perplexity(hw_logits_seq, targets)
    ref_int_ppl = _sequence_perplexity(ref_int_logits, targets)
    ref_fp32_ppl = _sequence_perplexity(ref_fp32_logits, targets)
    bit_exact = all(
        np.array_equal(a, b) for a, b in zip(hw_logits_seq, ref_int_logits, strict=True)
    )

    return BenchmarkResult(
        schema_version=BENCH_SCHEMA_VERSION,
        config_hash=cfg_hash,
        hwconfig_hash=hw_hash,
        model_hash=model_hash,
        git_commit=git_commit,
        arena_fnv1a_64=arena_crc_hex,
        backend=backend,
        model_arch=model_arch,
        model_name=model_name,
        n_layers=n_layers,
        clk_freq_hz=eff_clk,
        prompt_tokens=tuple(p_ids),
        generated_tokens=tuple(generated),
        prefill_tokens=pf_cnt,
        decode_tokens=len(generated),
        prefill_cycles=prefill_cycles,
        decode_cycles=decode_cycles,
        total_cycles=summ.total_cycles,
        bus_utilization=summ.bus_utilization,
        bytes_moved=summ.total_bytes_moved,
        mb_per_sec=summ.mb_per_sec,
        hw_ttft_ms=round(hw_ttft_s * 1000.0, 4),
        hw_prefill_tok_per_s=round(hw_pf_tps, 4),
        hw_decode_tok_per_s=round(hw_dec_tps, 4),
        wall_ttft_ms=round(wall_ttft_s * 1000.0, 4),
        wall_prefill_tok_per_s=round(wall_pf_tps, 4),
        wall_decode_tok_per_s=round(wall_dec_tps, 4),
        power_watts=power_watts,
        hw_joules_per_token=None if hw_j_tok is None else round(hw_j_tok, 6),
        wall_joules_per_token=None if wall_j_tok is None else round(wall_j_tok, 6),
        hw_perplexity=round(hw_ppl, 6),
        ref_int_perplexity=round(ref_int_ppl, 6),
        ref_fp32_perplexity=round(ref_fp32_ppl, 6),
        ppl_vs_ref_fp32_delta=round(hw_ppl - ref_fp32_ppl, 6),
        bit_exact_vs_ref_int=bit_exact,
    )


def format_benchmark_json(result: BenchmarkResult) -> str:
    """Serialize `BenchmarkResult` to canonical deterministic JSON."""
    doc = dataclasses.asdict(result)
    doc["prompt_tokens"] = list(result.prompt_tokens)
    doc["generated_tokens"] = list(result.generated_tokens)
    return json.dumps(doc, indent=2) + "\n"


def format_benchmark_markdown(result: BenchmarkResult) -> str:
    """Render `BenchmarkResult` as a human-readable Markdown summary table."""
    clk_mhz = result.clk_freq_hz / 1e6
    hw_j = (
        f"{result.hw_joules_per_token:.6f} J/tok (@ {result.power_watts:.2f} W)"
        if result.hw_joules_per_token is not None and result.power_watts is not None
        else "N/A (pass --power-watts)"
    )
    tok_row = (
        f"| Tokens (`prefill` / `decode`) | `{result.prefill_tokens}` / `{result.decode_tokens}` |"
    )
    pf_row = (
        f"| HW Prefill Throughput | `{result.hw_prefill_tok_per_s:.4f} tok/s` "
        f"(wall: `{result.wall_prefill_tok_per_s:.2f} tok/s`) |"
    )
    dec_row = (
        f"| HW Decode Throughput | `{result.hw_decode_tok_per_s:.4f} tok/s` "
        f"(wall: `{result.wall_decode_tok_per_s:.2f} tok/s`) |"
    )
    bw_row = (
        f"| Bus Utilization / BW | `{result.bus_utilization * 100.0:.2f}%` / "
        f"`{result.mb_per_sec:.4f} MB/s` |"
    )
    ppl_row = (
        f"| Perplexity (`hw` / `ref_int` / `ref_fp32`) | "
        f"`{result.hw_perplexity:.4f}` / `{result.ref_int_perplexity:.4f}` / "
        f"`{result.ref_fp32_perplexity:.4f}` "
        f"(`delta={result.ppl_vs_ref_fp32_delta:+.4f}`) |"
    )
    lines = [
        f"# Setun Benchmark Report (`{result.config_hash}`)",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| `config_hash` | `{result.config_hash}` |",
        f"| `hwconfig_hash` | `{result.hwconfig_hash}` |",
        f"| `model_hash` | `{result.model_hash}` (`arena={result.arena_fnv1a_64}`) |",
        f"| `git_commit` | `{result.git_commit}` |",
        f"| Backend / Clock | `{result.backend}` @ `{clk_mhz:.2f} MHz` |",
        f"| Model | `{result.model_name}` (`{result.model_arch}`, `{result.n_layers}` layers) |",
        tok_row,
        f"| HW TTFT | `{result.hw_ttft_ms:.4f} ms` (wall: `{result.wall_ttft_ms:.2f} ms`) |",
        pf_row,
        dec_row,
        bw_row,
        f"| Energy (`hw_joules/tok`) | `{hw_j}` |",
        ppl_row,
        f"| Bit-Exact vs Integer Reference | `{result.bit_exact_vs_ref_int}` |",
        "",
    ]
    return "\n".join(lines)
