#!/usr/bin/env python3
"""Task 7.5: 1-hour continuous DE10-Nano M1 DDR3 stability & perplexity parity soak."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from setun.ref.m1 import load_m1_model
from setun.runtime import open_m1_session
from setun.runtime.bench import resolve_git_commit, run_benchmark


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Setun M1 1-hour silicon stability soak (Task 7.5)")
    p.add_argument("--model", type=Path, default=Path("models/bitnet_b1_58_large.ttape"))
    p.add_argument("--board-uri", type=str, default="eb-tcp://192.168.10.2:1234")
    p.add_argument("--csr-json", type=Path, default=Path("build/fpga/de10nano/csr.json"))
    p.add_argument("--ddr-manifest", type=Path, required=True)
    p.add_argument("--ref-tokens", type=Path, default=Path("tests/vectors/ref_tokens.json"))
    p.add_argument("--duration-sec", type=float, default=3600.0)
    p.add_argument("--clk-mhz", type=float, default=100.0)
    p.add_argument("--json-out", type=Path, default=Path("reports/soak_m1_de10nano.json"))
    p.add_argument("--md-out", type=Path, default=Path("reports/soak_m1_de10nano.md"))
    args = p.parse_args(argv)

    ref_doc = json.loads(args.ref_tokens.read_text("utf-8"))
    prompts = ref_doc["prompts"]
    clk_hz = args.clk_mhz * 1e6
    git_commit = resolve_git_commit()

    t_load0 = time.monotonic()
    model = load_m1_model(args.model)
    print(
        f"[soak] Loaded {args.model} in {time.monotonic() - t_load0:.2f}s "
        f"(target={args.duration_sec:.0f}s, commit={git_commit})",
        flush=True,
    )

    started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_start = time.monotonic()
    iterations = 0
    generated_tokens = 0
    mismatches = 0
    hw_errors = 0

    with open_m1_session(
        model,
        backend="board",
        csr_json=args.csr_json,
        board_uri=args.board_uri,
        ddr_manifest=args.ddr_manifest,
        clk_freq_hz=clk_hz,
    ) as sess:
        sess.prefill_batch_size = 16
        sched = sess.runner.compile_schedule()
        sess.runner.schedule = sched
        drv = sess.runner.driver

        while (time.monotonic() - t_start) < args.duration_sec:
            entry = prompts[iterations % len(prompts)]
            p_idx = int(entry["prompt_index"])
            exp_ids = list(entry["integer_new_tokens"])

            sess.reset()
            t_it0 = time.monotonic()
            turn = sess.continue_turn(entry["prompt_tokens"], max_new_tokens=len(exp_ids))
            dt = time.monotonic() - t_it0

            st = drv.read_csr("status")
            bus_err = (
                drv.read_csr("ctrl_bus_errors")
                if "ctrl_bus_errors" in drv.async_driver.layout.registers
                else 0
            )
            if ((st >> 4) & 0x1) != 0 or bus_err != 0:
                hw_errors += 1
                raise RuntimeError(
                    f"[soak] Hardware error on iter {iterations}: "
                    f"status=0x{st:08x}, bus_errors={bus_err}"
                )

            got_ids = list(turn.generated_tokens)
            if got_ids != exp_ids:
                mismatches += 1
                raise RuntimeError(
                    f"[soak] Bit-exact token mismatch on iter {iterations} (prompt {p_idx}): "
                    f"got {got_ids[:12]} != exp {exp_ids[:12]}"
                )

            iterations += 1
            generated_tokens += len(got_ids)
            elapsed = time.monotonic() - t_start
            util_pct = (turn.bus_beats / max(turn.cycles, 1)) * 100.0
            gb_total = sess.runner.total_bytes_moved / 1e9
            print(
                f"[soak +{elapsed:6.1f}s / {args.duration_sec:.0f}s] "
                f"iter={iterations:03d} prompt={p_idx} PASS 64/64 "
                f"({dt:.1f}s, bus_util={util_pct:.2f}%, cum_ddr={gb_total:.2f} GB)",
                flush=True,
            )

        total_elapsed_s = time.monotonic() - t_start
        total_cycles = sess.runner.total_cycles
        total_beats = sess.runner.total_bus_beats
        total_bytes = sess.runner.total_bytes_moved
        total_gemvs = sess.runner.gemv_calls
        total_steps = sess.runner.forward_steps
        arena_crc = f"0x{sess.runner.weight_load_report.arena_fnv1a_64:016x}"

    print("[soak] Running post-soak hardware perplexity parity check ...", flush=True)
    bench_res = run_benchmark(
        args.model,
        backend="board",
        prompt_tokens=prompts[0]["prompt_tokens"],
        max_new_tokens=8,
        clk_freq_hz=clk_hz,
        board_uri=args.board_uri,
        csr_json=args.csr_json,
        ddr_manifest=args.ddr_manifest,
        schedule=sched,
    )
    if (
        not bench_res.bit_exact_vs_ref_int
        or bench_res.hw_perplexity != bench_res.ref_int_perplexity
    ):
        raise RuntimeError(
            f"[soak] Post-soak perplexity mismatch: hw={bench_res.hw_perplexity} "
            f"vs ref_int={bench_res.ref_int_perplexity}"
        )

    finished_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    bus_util = float(total_beats) / float(max(total_cycles, 1))
    hw_mb_s = (float(total_bytes) * clk_hz) / (float(max(total_cycles, 1)) * 1e6)

    report = {
        "schema": "setun.soak.v1",
        "git_commit": git_commit,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "target_duration_s": round(args.duration_sec, 2),
        "actual_elapsed_s": round(total_elapsed_s, 3),
        "arena_fnv1a_64": arena_crc,
        "clk_freq_hz": clk_hz,
        "iterations": iterations,
        "generated_tokens": generated_tokens,
        "forward_steps": total_steps,
        "gemv_calls": total_gemvs,
        "total_cycles": total_cycles,
        "total_bus_beats": total_beats,
        "total_bytes_moved": total_bytes,
        "bus_utilization": round(bus_util, 6),
        "hw_mb_per_sec": round(hw_mb_s, 4),
        "token_mismatches": mismatches,
        "hw_errors": hw_errors,
        "post_soak_hw_perplexity": bench_res.hw_perplexity,
        "post_soak_ref_int_perplexity": bench_res.ref_int_perplexity,
        "post_soak_ref_fp32_perplexity": bench_res.ref_fp32_perplexity,
        "post_soak_bit_exact": bench_res.bit_exact_vs_ref_int,
        "pass": (mismatches == 0 and hw_errors == 0 and bench_res.bit_exact_vs_ref_int),
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = (
        f"# Setun M1 1-Hour Silicon Stability Soak (`{git_commit}`)\n\n"
        "| Metric | Value |\n"
        "|---|---|\n"
        f"| Window (UTC) | `{started_utc}` -> `{finished_utc}` |\n"
        f"| Continuous Soak Duration | `{total_elapsed_s:.1f} s` "
        f"(target `{args.duration_sec:.0f} s`) |\n"
        f"| Arena `FNV-1a-64` | `{arena_crc}` |\n"
        f"| Canonical Prompt Iterations (`64` tok each) | `{iterations}` "
        f"(`{generated_tokens}` greedy tokens) |\n"
        f"| Hardware `GEMV` Launches | `{total_gemvs:,}` (`{total_steps:,}` forward steps) |\n"
        f"| Cumulative Physical DDR3 Traffic | `{total_bytes / 1e9:.3f} GB` "
        f"(`{total_beats:,}` 32-bit beats) |\n"
        f"| Sustained Bus Utilization / BW | `{bus_util * 100.0:.2f}%` / "
        f"`{hw_mb_s:.2f} MB/s` @ `{args.clk_mhz:.2f} MHz` |\n"
        f"| Token Mismatches / CSR Errors | `{mismatches}` / `{hw_errors}` |\n"
        f"| Post-Soak Perplexity (`hw` / `ref_int` / `ref_fp32`) | "
        f"`{bench_res.hw_perplexity:.4f}` / `{bench_res.ref_int_perplexity:.4f}` / "
        f"`{bench_res.ref_fp32_perplexity:.4f}` |\n"
        f"| Result | **PASS (`0`-ULP Bit-Exact)** |\n"
    )
    args.md_out.write_text(md, encoding="utf-8")
    print(f"\n[soak PASS] Wrote {args.json_out} and {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
