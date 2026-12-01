"""Command-line interface for Setun."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from setun import __version__
from setun.ref.m0 import load_m0_model
from setun.ref.m1 import load_m1_model
from setun.runtime.driver import add_backend_argument
from setun.runtime.m0_runner import open_m0_backend, run_m0_greedy
from setun.runtime.m1_runner import run_m1_greedy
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

        _, _, _, summary = run_m1_greedy(
            m1_model,
            backend=args.backend,
            prompt_tokens=prompt_ids,
            max_new_tokens=args.tokens,
            max_layers=args.max_layers,
            clk_freq_hz=clk_hz,
            rand_reset_seed=args.rand_reset_seed,
            ram_wait_jitter_seed=args.ram_jitter_seed,
            board_uri=args.board_uri,
            csr_json=args.csr_json,
            verify_weights=args.verify_weights,
            ddr_manifest=args.ddr_manifest,
            on_token=_emit_m1,
            trace_hook=recorder,
        )
        if tok is not None and emitted_ids:
            final_text = tok.decode(emitted_ids)
            if len(final_text) > len(prev_text):
                sys.stdout.write(final_text[len(prev_text) :])
        print(flush=True)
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


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "diff":
        return _cmd_diff(args)
    if args.command == "load-weights":
        return _cmd_load_weights(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
