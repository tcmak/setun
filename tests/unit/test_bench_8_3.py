"""Task 8.3a tests: `setun bench` reproducibility, config_hash, PPL & Verilator sim parity."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from setun.cli import main as cli_main
from setun.ref.m1 import load_m1_model
from setun.runtime import run_benchmark
from setun.runtime.bench import resolve_git_commit
from setun.runtime.weight_loader import export_ttape_sd_image
from tests.unit.test_cli_m1_7_4 import _make_utf8_test_tokenizer
from tests.unit.test_m1_runner import _build_test_m1_ttape


def test_bench_m1_and_m0_reproducibility_power_and_cli(tmp_path: Path) -> None:
    ttape_path = _build_test_m1_ttape(tmp_path)
    model = load_m1_model(ttape_path)
    tok_path = _make_utf8_test_tokenizer(tmp_path / "tok.json", model.config.vocab_size)
    sd_rep = export_ttape_sd_image(ttape_path, tmp_path / "sd")

    # 1. Validation guards & git-commit fallback
    with pytest.raises(ValueError, match="non-empty"):
        run_benchmark(ttape_path, prompt_tokens=(), max_new_tokens=2)
    with pytest.raises(ValueError, match="max_new_tokens must be >= 1"):
        run_benchmark(ttape_path, prompt_tokens=(1,), max_new_tokens=0)
    with pytest.raises(ValueError, match="power_watts must be > 0"):
        run_benchmark(ttape_path, prompt_tokens=(1,), max_new_tokens=1, power_watts=0.0)
    with patch("setun.runtime.bench.subprocess.check_output", side_effect=OSError("no git")):
        assert resolve_git_commit(tmp_path) == "unknown"

    # 2. Deterministic config_hash across runs & sensitivity to hwconfig / model slice
    r1 = run_benchmark(
        ttape_path,
        backend="ref",
        prompt_tokens=(1, 3),
        max_new_tokens=1,
        clk_freq_hz=100e6,
        ddr_manifest=sd_rep.manifest_path,
    )
    r2 = run_benchmark(
        ttape_path,
        backend="ref",
        prompt_tokens=(1, 3),
        max_new_tokens=1,
        clk_freq_hz=100e6,
        ddr_manifest=sd_rep.manifest_path,
    )
    assert r1.config_hash == r2.config_hash
    assert r1.hw_ttft_ms == r2.hw_ttft_ms
    assert r1.bit_exact_vs_ref_int is True
    assert r1.hw_joules_per_token is None

    r_diff_clk = run_benchmark(ttape_path, backend="ref", clk_freq_hz=50e6, max_new_tokens=2)
    r_diff_layers = run_benchmark(ttape_path, backend="ref", max_layers=1, max_new_tokens=2)
    assert r_diff_clk.config_hash != r1.config_hash
    assert r_diff_layers.config_hash != r1.config_hash

    # 3. CLI M1 run with --tokenizer, --power-watts, --json, --json-out, --md-out
    json_out = tmp_path / "reports" / "m1_bench.json"
    md_out = tmp_path / "reports" / "m1_bench.md"
    out_js, err_js = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_js), contextlib.redirect_stderr(err_js):
        assert (
            cli_main(
                [
                    "bench",
                    str(ttape_path),
                    "--backend",
                    "ref",
                    "--prompt",
                    "Setun",
                    "--tokenizer",
                    str(tok_path),
                    "--tokens",
                    "3",
                    "--clk-mhz",
                    "100",
                    "--power-watts",
                    "4.2",
                    "--json",
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                ]
            )
            == 0
        )
    doc = json.loads(out_js.getvalue())
    assert doc["config_hash"] and doc["bit_exact_vs_ref_int"] is True
    assert doc["hw_joules_per_token"] > 0.0
    assert json_out.exists() and md_out.exists()
    assert doc["config_hash"] in md_out.read_text("utf-8")
    assert "[setun bench] config_hash=" in err_js.getvalue()

    # 4. CLI M0 run (Markdown stdout mode, no --power-watts)
    out_m0, err_m0 = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_m0), contextlib.redirect_stderr(err_m0):
        assert (
            cli_main(
                [
                    "bench",
                    "models/m0_toy.ttape",
                    "--backend",
                    "ref",
                    "--prompt",
                    "1,2",
                    "--tokens",
                    "3",
                ]
            )
            == 0
        )
    assert "# Setun Benchmark Report" in out_m0.getvalue()
    assert "N/A (pass --power-watts)" in out_m0.getvalue()


@pytest.mark.slow
def test_bench_verilator_sim_single_command_reproducible() -> None:
    res = run_benchmark(
        "models/m0_toy.ttape",
        backend="sim",
        prompt_tokens=(1, 2),
        max_new_tokens=2,
    )
    assert res.bit_exact_vs_ref_int is True
    assert res.hw_perplexity == res.ref_int_perplexity
    assert res.total_cycles > 0 and len(res.config_hash) == 16
