"""Command-line interface for Setun."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from setun import __version__
from setun.ref.m0 import load_m0_model
from setun.ref.m1 import load_m1_model
from setun.runtime.bench import (
    format_benchmark_json,
    format_benchmark_markdown,
    run_benchmark,
)
from setun.runtime.driver import add_backend_argument
from setun.runtime.edge_abi import export_m1_edge_bundle
from setun.runtime.m0_runner import open_m0_backend, run_m0_greedy
from setun.runtime.schedule import load_m1_schedule, save_m1_schedule
from setun.runtime.session import open_m1_session
from setun.runtime.tokenizer import HFTokenizerLite
from setun.runtime.trace import (
    TraceRecorder,
    diff_traces,
    format_diff_report,
    load_trace,
    save_trace,
)
from setun.runtime.weight_loader import (
    export_ttape_sd_image,
    is_m1_ttape,
    load_ttape_to_ddr,
    verify_ttape_container,
)


def get_git_hash() -> str:
    """Return the short git commit hash of the repo, or 'unknown'."""
    repo_root = Path(__file__).resolve().parent.parent
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def get_version_string() -> str:
    return f"setun {__version__} ({get_git_hash()})"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="setun",
        description="Setun: LiteX-native ternary LLM toolchain",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=get_version_string(),
    )
    subparsers = parser.add_subparsers(dest="command")

    run_p = subparsers.add_parser(
        "run",
        help="Run hybrid M0/M1 greedy decode across ref, sim, or board backends (Tasks 3.4 & 7.4)",
    )
    run_p.add_argument(
        "model",
        type=Path,
        help="Path to M0/M1 .ttape (TTAPE-extended v1.0) or .stm0 model file",
    )
    add_backend_argument(run_p, default="ref")
    run_p.add_argument(
        "--tokens",
        type=int,
        default=16,
        help="Number of new tokens to generate greedily (default: 16)",
    )
    run_p.add_argument(
        "--prompt",
        type=str,
        default="1",
        help="Comma-separated token IDs, or raw text when --tokenizer is passed (default: '1')",
    )
    run_p.add_argument(
        "--clk-mhz",
        type=float,
        default=None,
        help="Optional clock frequency override in MHz for MB/s calculation",
    )
    run_p.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="Optional output path for per-op STRC binary trace (for `setun diff`)",
    )
    run_p.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Optional HF tokenizer.json for text prompts & decoded output",
    )
    run_p.add_argument(
        "--max-layers",
        type=int,
        default=None,
        help="Optional layer limit (1..n_layers) for M1 bring-up (Task 7.2)",
    )
    run_p.add_argument(
        "--ddr-manifest",
        type=Path,
        default=None,
        help="Preloaded SD/DDR .ddr.json manifest (skips UART/DMA weight upload)",
    )
    run_p.add_argument("--rand-reset-seed", type=int, default=None)
    run_p.add_argument("--ram-jitter-seed", type=int, default=0)
    run_p.add_argument(
        "--verify-weights",
        action="store_true",
        default=None,
        help="Force DDR readback FNV-1a verification (enabled automatically on --backend board)",
    )
    run_p.add_argument(
        "--schedule",
        type=Path,
        default=None,
        help="Precompiled M1 .sched.json descriptor schedule for fast-path execution (8.1b)",
    )
    run_p.add_argument(
        "--export-schedule",
        type=Path,
        default=None,
        help="Export compiled M1 .sched.json launch schedule for the staged arena (8.1b)",
    )
    run_p.add_argument(
        "--turn",
        action="append",
        default=None,
        help="Additional user prompt turn(s) executed sequentially in one KV session (8.1b)",
    )

    lw_p = subparsers.add_parser(
        "load-weights",
        help=("Stream .ttape weights to DDR or export SD image with FNV-1a verification (6.4)"),
    )
    lw_p.add_argument("model", type=Path, help="Path to .ttape model file")
    add_backend_argument(lw_p, default="board")
    lw_p.add_argument(
        "--sd-out",
        type=Path,
        default=None,
        help="Export raw .ddr.bin + .ddr.json manifest to directory instead of bus upload",
    )
    lw_p.add_argument(
        "--base-addr",
        type=lambda x: int(x, 0),
        default=0x4000_0000,
        help="DDR base address for --sd-out export (default: 0x40000000)",
    )
    lw_p.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip DDR readback FNV-1a verification after bus upload",
    )

    diff_p = subparsers.add_parser(
        "diff",
        help="Compare two STRC execution traces and localize first divergence (Task 3.5)",
    )
    diff_p.add_argument("trace_a", type=Path, help="Reference STRC trace file")
    diff_p.add_argument("trace_b", type=Path, help="Candidate STRC trace file")
    diff_p.add_argument(
        "--atol",
        type=float,
        default=0.0,
        help="Absolute tolerance (default: 0.0 bit-exact)",
    )
    diff_p.add_argument(
        "--rtol",
        type=float,
        default=0.0,
        help="Relative tolerance (default: 0.0 bit-exact)",
    )
    diff_p.add_argument(
        "--context",
        type=int,
        default=3,
        help="Number of surrounding ops to display on mismatch (default: 3)",
    )
    bench_p = subparsers.add_parser(
        "bench",
        help="Reproducible decode/prefill/TTFT/J-per-tok/perplexity benchmark harness (8.3)",
    )
    bench_p.add_argument(
        "model",
        type=Path,
        help="Path to M0 or M1 .ttape / .stm0 model file",
    )
    add_backend_argument(bench_p)
    bench_p.add_argument(
        "--prompt",
        type=str,
        default="1,2",
        help="Comma-separated token IDs, or raw text when --tokenizer is provided",
    )
    bench_p.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Optional HuggingFace tokenizer.json for text prompts",
    )
    bench_p.add_argument(
        "--prefill-batch-size",
        type=int,
        default=16,
        help="Prompt prefill GEMM batch size (1..16, default: 16; 1 for token-by-token)",
    )
    bench_p.add_argument(
        "--tokens",
        type=int,
        default=4,
        help="Number of greedy tokens to decode (default: 4)",
    )
    bench_p.add_argument(
        "--max-layers",
        type=int,
        default=None,
        help="Optional M1 layer slice for smoke/RTL sim runs",
    )
    bench_p.add_argument(
        "--clk-mhz",
        type=float,
        default=None,
        help="Override nominal clock frequency (MHz) for cycle-projected tok/s & TTFT",
    )
    bench_p.add_argument(
        "--power-watts",
        type=float,
        default=None,
        help="Optional measured board/rail power (W) to compute joules/token",
    )
    bench_p.add_argument(
        "--schedule",
        type=Path,
        default=None,
        help="Optional precompiled M1 .sched.json descriptor schedule",
    )
    bench_p.add_argument(
        "--ddr-manifest",
        type=Path,
        default=None,
        help="Optional pre-loaded DDR manifest JSON",
    )
    bench_p.add_argument(
        "--verify-weights",
        action="store_true",
        default=None,
        help="Force DDR readback FNV-1a verification",
    )
    bench_p.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON benchmark record to stdout instead of Markdown table",
    )
    bench_p.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write JSON benchmark artifact to path",
    )
    bench_p.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Write Markdown benchmark report to path",
    )

    edge_p = subparsers.add_parser(
        "export-edge",
        help="Export zero-parse mmap .sched.bin + .weights.bin + setun_abi.h bundle (8.1c)",
    )
    edge_p.add_argument("model", type=Path, help="Path to M1 .ttape checkpoint")
    edge_p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for .sched.bin, .weights.bin, and setun_abi.h",
    )
    edge_p.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Optional HF tokenizer.json to pack BPE/Unigram tables into .weights.bin",
    )
    edge_p.add_argument(
        "--ddr-manifest",
        type=Path,
        default=None,
        help="Optional pre-generated .ddr.json arena manifest",
    )
    edge_p.add_argument(
        "--base-addr",
        type=lambda x: int(x, 0),
        default=0x4000_0000,
        help="SoC DDR base address when building arena layout (default: 0x40000000)",
    )
    edge_p.add_argument(
        "--hw-max-rows",
        type=int,
        default=None,
        help="Optional row-chunk ceiling per tile descriptor",
    )
    edge_p.add_argument(
        "--include-ddr-bin",
        action="store_true",
        help="Also emit <stem>.ddr.bin + <stem>.ddr.json ternary arena image in --out-dir",
    )

    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    if args.tokens < 1:
        raise ValueError(f"[setun run] --tokens must be >= 1, got {args.tokens}.")
    if args.clk_mhz is not None and args.clk_mhz <= 0.0:
        raise ValueError(f"[setun run] --clk-mhz must be > 0, got {args.clk_mhz}.")

    tok = HFTokenizerLite.from_file(args.tokenizer) if args.tokenizer is not None else None
    if tok is not None:
        prompt_ids = tok.encode(args.prompt, add_bos=True)
    else:
        prompt_parts = [p.strip() for p in args.prompt.split(",") if p.strip()]
        if not prompt_parts:
            raise ValueError("[setun run] --prompt must contain at least one integer token ID.")
        prompt_ids = [int(p) for p in prompt_parts]

    clk_hz = (args.clk_mhz * 1e6) if args.clk_mhz is not None else None
    is_m1 = False
    if args.model.suffix == ".ttape":
        verify_ttape_container(args.model)
        is_m1 = is_m1_ttape(args.model)

    if is_m1:
        m1_model = load_m1_model(args.model)
        sched_obj = load_m1_schedule(args.schedule) if args.schedule is not None else None
        recorder = (
            TraceRecorder(
                metadata={
                    "backend": args.backend,
                    "model": m1_model.config.model_type,
                    "prompt": prompt_ids,
                    "tokens": args.tokens,
                }
            )
            if args.trace is not None
            else None
        )

        with open_m1_session(
            m1_model,
            backend=args.backend,
            max_layers=args.max_layers,
            clk_freq_hz=clk_hz,
            rand_reset_seed=args.rand_reset_seed,
            ram_wait_jitter_seed=args.ram_jitter_seed,
            board_uri=args.board_uri,
            csr_json=args.csr_json,
            verify_weights=args.verify_weights,
            ddr_manifest=args.ddr_manifest,
            schedule=sched_obj,
        ) as sess:
            if args.export_schedule is not None:
                compiled = sess.runner.compile_schedule()
                save_m1_schedule(compiled, args.export_schedule)
                if sess.runner.schedule is None:
                    sess.runner.schedule = compiled

            turns_raw: list[list[int]] = [prompt_ids]
            for extra in args.turn or []:
                if tok is not None:
                    turns_raw.append(tok.encode(extra, add_bos=False))
                else:
                    parts = [p.strip() for p in extra.split(",") if p.strip()]
                    turns_raw.append([int(p) for p in parts])

            def _run_m1_turn(t_ids: list[int]) -> list[int]:
                emitted_ids: list[int] = []
                prev_text = ""

                def _emit_m1(tok_id: int) -> None:
                    nonlocal prev_text
                    emitted_ids.append(tok_id)
                    if tok is not None:
                        cur_text = tok.decode(emitted_ids)
                        safe_text = cur_text.rstrip("\ufffd")
                        if len(safe_text) > len(prev_text):
                            sys.stdout.write(safe_text[len(prev_text) :])
                            prev_text = safe_text
                    else:
                        prefix = " " if len(emitted_ids) > 1 else ""
                        sys.stdout.write(f"{prefix}{tok_id}")
                    sys.stdout.flush()

                sess.continue_turn(
                    t_ids,
                    max_new_tokens=args.tokens,
                    on_token=_emit_m1,
                    trace_hook=recorder,
                )
                if tok is not None and emitted_ids:
                    final_text = tok.decode(emitted_ids)
                    if len(final_text) > len(prev_text):
                        sys.stdout.write(final_text[len(prev_text) :])
                return emitted_ids

            all_generated: list[int] = []
            for t_idx, t_ids in enumerate(turns_raw):
                if t_idx > 0:
                    sys.stdout.write("\n")
                all_generated.extend(_run_m1_turn(t_ids))

            print(flush=True)
            summary = sess.runner.summary(prompt_ids, all_generated)

        if args.trace is not None and recorder is not None:
            save_trace(args.trace, recorder.entries, metadata=recorder.metadata)
        clk_mhz = summary.backend_clk_hz / 1e6
        print(
            f"[setun run] backend={args.backend} model={m1_model.config.model_type} "
            f"prompt={list(summary.prompt_tokens)} tokens={len(summary.generated_tokens)} "
            f"forward_steps={summary.forward_steps} gemv_calls={summary.gemv_calls}",
            file=sys.stderr,
        )
        print(
            f"[setun perf] total_cycles={summary.total_cycles} "
            f"cycles/tok={summary.cycles_per_token:.1f} "
            f"bus_beats={summary.total_bus_beats} "
            f"bus_util={summary.bus_utilization * 100.0:.2f}% "
            f"bytes_moved={summary.total_bytes_moved} "
            f"MB/s={summary.mb_per_sec:.4f} (clk={clk_mhz:.2f} MHz)",
            file=sys.stderr,
        )
        return 0

    model = load_m0_model(args.model)

    recorder = (
        TraceRecorder(
            metadata={
                "backend": args.backend,
                "model": model.config.name,
                "prompt": prompt_ids,
                "tokens": args.tokens,
            }
        )
        if args.trace is not None
        else None
    )

    emitted = 0

    def _emit_token(tok: int) -> None:
        nonlocal emitted
        prefix = " " if emitted > 0 else ""
        sys.stdout.write(f"{prefix}{tok}")
        sys.stdout.flush()
        emitted += 1

    _, _, _, summary = run_m0_greedy(
        model,
        backend=args.backend,
        prompt_tokens=prompt_ids,
        max_new_tokens=args.tokens,
        clk_freq_hz=clk_hz,
        rand_reset_seed=args.rand_reset_seed,
        ram_wait_jitter_seed=args.ram_jitter_seed,
        board_uri=args.board_uri,
        csr_json=args.csr_json,
        verify_weights=args.verify_weights,
        on_token=_emit_token,
        trace_hook=recorder,
    )
    print(flush=True)

    if args.trace is not None and recorder is not None:
        save_trace(args.trace, recorder.entries, metadata=recorder.metadata)

    clk_mhz = summary.backend_clk_hz / 1e6
    print(
        f"[setun run] backend={args.backend} model={model.config.name} "
        f"prompt={list(summary.prompt_tokens)} tokens={len(summary.generated_tokens)} "
        f"forward_steps={summary.forward_steps} gemv_calls={summary.gemv_calls}",
        file=sys.stderr,
    )
    print(
        f"[setun perf] total_cycles={summary.total_cycles} "
        f"cycles/tok={summary.cycles_per_token:.1f} "
        f"bus_beats={summary.total_bus_beats} "
        f"bus_util={summary.bus_utilization * 100.0:.2f}% "
        f"bytes_moved={summary.total_bytes_moved} "
        f"MB/s={summary.mb_per_sec:.4f} (clk={clk_mhz:.2f} MHz)",
        file=sys.stderr,
    )
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    if args.atol < 0.0:
        raise ValueError(f"[setun diff] --atol must be >= 0, got {args.atol}.")
    if args.rtol < 0.0:
        raise ValueError(f"[setun diff] --rtol must be >= 0, got {args.rtol}.")
    if args.context < 0:
        raise ValueError(f"[setun diff] --context must be >= 0, got {args.context}.")

    entries_a, _ = load_trace(args.trace_a)
    entries_b, _ = load_trace(args.trace_b)
    res = diff_traces(
        entries_a,
        entries_b,
        atol=args.atol,
        rtol=args.rtol,
        context=args.context,
    )
    print(format_diff_report(res))
    return 0 if res.matched else 1


def _cmd_load_weights(args: argparse.Namespace) -> int:
    if args.sd_out is not None:
        rep_sd = export_ttape_sd_image(args.model, args.sd_out, base_addr=args.base_addr)
        print(
            f"[setun load-weights] mode=sd bin={rep_sd.bin_path} manifest={rep_sd.manifest_path} "
            f"bytes={rep_sd.arena_size_bytes} hdr_fnv1a32=0x{rep_sd.header_fnv1a_32:08x} "
            f"arena_fnv1a32=0x{rep_sd.arena_fnv1a_32:08x} MB/s={rep_sd.mb_per_sec:.4f}",
            file=sys.stderr,
        )
        print(rep_sd.uboot_fatload_cmd)
        return 0

    model = load_m0_model(args.model)
    with open_m0_backend(
        model,
        args.backend,
        board_uri=args.board_uri,
        csr_json=args.csr_json,
    ) as drv:
        rep = load_ttape_to_ddr(args.model, drv, verify=not args.no_verify)
    print(
        f"[setun load-weights] backend={args.backend} model={rep.model_name} "
        f"base=0x{rep.base_addr:08x} bytes={rep.arena_size_bytes} "
        f"hdr_fnv1a32=0x{(rep.header_fnv1a_32 or 0):08x} "
        f"arena_fnv1a32=0x{rep.arena_fnv1a_32:08x} verified={rep.verified} "
        f"write_MB/s={rep.write_mb_per_sec:.4f} verify_MB/s={rep.verify_mb_per_sec:.4f}",
        file=sys.stderr,
    )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    tok = HFTokenizerLite.from_file(args.tokenizer) if args.tokenizer is not None else None
    if tok is not None:
        prompt_ids = tok.encode(args.prompt, add_bos=True)
    else:
        raw_parts = [p.strip() for p in args.prompt.split(",") if p.strip()]
        prompt_ids = [int(p) for p in raw_parts]

    clk_hz = args.clk_mhz * 1e6 if args.clk_mhz is not None else None
    res = run_benchmark(
        args.model,
        backend=args.backend,
        prompt_tokens=prompt_ids,
        max_new_tokens=args.tokens,
        max_layers=args.max_layers,
        clk_freq_hz=clk_hz,
        power_watts=args.power_watts,
        schedule=args.schedule,
        board_uri=args.board_uri,
        csr_json=args.csr_json,
        verify_weights=args.verify_weights,
        ddr_manifest=args.ddr_manifest,
        prefill_batch_size=args.prefill_batch_size,
    )
    js_str = format_benchmark_json(res)
    md_str = format_benchmark_markdown(res)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(js_str, encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_str, encoding="utf-8")

    sys.stdout.write(js_str if args.json else md_str)
    print(
        f"[setun bench] config_hash={res.config_hash} backend={res.backend} "
        f"model={res.model_name} hw_decode_tok/s={res.hw_decode_tok_per_s:.4f} "
        f"hw_ttft_ms={res.hw_ttft_ms:.4f} ppl={res.hw_perplexity:.4f} "
        f"bit_exact={res.bit_exact_vs_ref_int}",
        file=sys.stderr,
    )
    return 0


def _cmd_export_edge(args: argparse.Namespace) -> int:
    rep = export_m1_edge_bundle(
        args.model,
        args.out_dir,
        tokenizer_path=args.tokenizer,
        ddr_manifest=args.ddr_manifest,
        base_addr=args.base_addr,
        hw_max_rows=args.hw_max_rows,
        include_ddr_bin=args.include_ddr_bin,
    )
    print(
        f"[setun export-edge] sched={rep.sched_bin_path} weights={rep.weights_bin_path} "
        f"header={rep.abi_header_path} projs={rep.n_projections} tiles={rep.n_tiles} "
        f"tensors={rep.n_tensors} vocab={rep.vocab_size} "
        f"arena_fnv1a64=0x{rep.arena_fnv1a_64:016x} "
        f"sched_fnv1a64=0x{rep.schedule_fnv1a_64:016x}",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "diff":
        return _cmd_diff(args)
    if args.command == "load-weights":
        return _cmd_load_weights(args)
    if args.command == "bench":
        return _cmd_bench(args)
    if args.command == "export-edge":
        return _cmd_export_edge(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
