"""Task 8.1b tests: M1LaunchSchedule compilation, checksum guards, --schedule & --turn CLI."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from setun.cli import main as cli_main
from setun.ref.format import PackedTernaryTensor, pack_ternary_tensor, unpack_ternary_tensor
from setun.ref.m1 import generate_m1_greedy, load_m1_model
from setun.runtime import (
    compile_m1_schedule,
    diff_traces,
    load_m1_schedule,
    load_trace,
    open_m1_session,
    save_m1_schedule,
)
from setun.runtime.m1_runner import run_m1_greedy
from setun.runtime.schedule import validate_schedule_against_report
from tests.unit.test_cli_m1_7_4 import _make_utf8_test_tokenizer
from tests.unit.test_m1_runner import _build_test_m1_ttape


def test_m1_schedule_roundtrip_chunking_and_validation_guards(tmp_path: Path) -> None:
    ttape_path = _build_test_m1_ttape(tmp_path)
    model = load_m1_model(ttape_path)

    # Compile multi-tile schedule (hw_max_rows=32 splits 64-row & 128-row projections)
    with open_m1_session(model, backend="ref", hw_max_rows=32) as sess_dyn:
        sched = compile_m1_schedule(model, sess_dyn.runner.weight_load_report, hw_max_rows=32)
        sched_path = save_m1_schedule(sched, tmp_path / "m1_chunked.sched.json")
        dyn_res = sess_dyn.continue_turn([1, 3, 4], max_new_tokens=4)

    loaded = load_m1_schedule(sched_path)
    assert loaded.schedule_fnv1a_64 == sched.schedule_fnv1a_64
    assert len(loaded.projections[(0, "gate_proj")].tiles) > 1

    # Scheduled execution matches dynamic execution bit-for-bit on tokens, cycles, and beats
    gen_s, logits_s, _, summ_s = run_m1_greedy(
        model,
        backend="ref",
        prompt_tokens=[1, 3, 4],
        max_new_tokens=4,
        hw_max_rows=32,
        schedule=sched_path,
    )
    assert gen_s == list(dyn_res.generated_tokens)
    np.testing.assert_array_equal(logits_s, dyn_res.logits)
    assert summ_s.total_cycles == dyn_res.cycles
    assert summ_s.total_bus_beats == dyn_res.bus_beats

    # Also cover unaligned k_cols < k_pad padding path (64 cols with group_size=128)
    def _repack_g128(pt: PackedTernaryTensor) -> PackedTernaryTensor:
        w, sc, sh = unpack_ternary_tensor(pt)
        return pack_ternary_tensor(w, sc[:, :1], group_size=128, shift=sh)

    l0 = model.layers[0]
    odd_layer = dataclasses.replace(
        l0,
        **{
            f.name: _repack_g128(getattr(l0, f.name))
            for f in dataclasses.fields(l0)
            if isinstance(getattr(l0, f.name), PackedTernaryTensor)
        },
    )
    odd_cfg = dataclasses.replace(model.config, n_layers=1, group_size=128)
    odd_model = dataclasses.replace(model, config=odd_cfg, layers=(odd_layer,))
    with open_m1_session(odd_model, backend="ref") as s_odd:
        s_odd.runner.schedule = s_odd.runner.compile_schedule()
        r_odd = s_odd.continue_turn([1, 2], max_new_tokens=2)
    assert [1, 2, *r_odd.generated_tokens] == generate_m1_greedy(
        odd_model, [1, 2], max_new_tokens=2
    )

    # Integrity & compatibility error guards
    bad_ver = tmp_path / "bad_ver.sched.json"
    doc = json.loads(sched_path.read_text("utf-8"))
    doc["format_version"] = "setun.schedule.v0"
    bad_ver.write_text(json.dumps(doc), "utf-8")
    with pytest.raises(ValueError, match="Unsupported schedule version"):
        load_m1_schedule(bad_ver)

    tampered = tmp_path / "tampered.sched.json"
    doc2 = json.loads(sched_path.read_text("utf-8"))
    doc2["base_addr"] += 4096
    tampered.write_text(json.dumps(doc2), "utf-8")
    with pytest.raises(ValueError, match="Schedule FNV-1a-64 mismatch"):
        load_m1_schedule(tampered)

    with pytest.raises(ValueError, match="Schedule n_layers"):
        with open_m1_session(model, backend="ref", max_layers=1, schedule=loaded):
            pass

    @dataclass
    class _FakeReport:
        arena_fnv1a_64: int = 0xDEADBEEFCAFEBABE
        base_addr: int = 0x4000_0000

    with pytest.raises(ValueError, match="Schedule DDR arena hash"):
        validate_schedule_against_report(loaded, model, _FakeReport())  # type: ignore[arg-type]


def test_cli_m1_export_schedule_and_multiturn_parity(tmp_path: Path) -> None:
    ttape_path = _build_test_m1_ttape(tmp_path)
    model = load_m1_model(ttape_path)
    tok_path = _make_utf8_test_tokenizer(tmp_path / "tok.json", model.config.vocab_size)

    sched_file = tmp_path / "exported.sched.json"
    trace_dyn = tmp_path / "dyn.strc"
    trace_sch = tmp_path / "sch.strc"

    # 1. Dynamic run without schedule (baseline trace)
    out_a, err_a = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_a), contextlib.redirect_stderr(err_a):
        assert (
            cli_main(
                [
                    "run",
                    str(ttape_path),
                    "--prompt",
                    "1,3",
                    "--turn",
                    "4,5",
                    "--tokens",
                    "2",
                    "--trace",
                    str(trace_dyn),
                ]
            )
            == 0
        )

    # 2. Export schedule on first run, then re-run using --schedule and compare STRC traces
    out_b, err_b = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_b), contextlib.redirect_stderr(err_b):
        assert (
            cli_main(
                [
                    "run",
                    str(ttape_path),
                    "--prompt",
                    "1,3",
                    "--export-schedule",
                    str(sched_file),
                    "--tokens",
                    "2",
                ]
            )
            == 0
        )
    assert sched_file.exists()

    out_c, err_c = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_c), contextlib.redirect_stderr(err_c):
        assert (
            cli_main(
                [
                    "run",
                    str(ttape_path),
                    "--schedule",
                    str(sched_file),
                    "--prompt",
                    "1,3",
                    "--turn",
                    "4,5",
                    "--tokens",
                    "2",
                    "--trace",
                    str(trace_sch),
                ]
            )
            == 0
        )
    assert out_a.getvalue() == out_c.getvalue()
    ent_a, _ = load_trace(trace_dyn)
    ent_c, _ = load_trace(trace_sch)
    assert diff_traces(ent_a, ent_c).matched

    # Verify multi-turn CLI text mode with --tokenizer + --turn
    out_t, err_t = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_t), contextlib.redirect_stderr(err_t):
        assert (
            cli_main(
                [
                    "run",
                    str(ttape_path),
                    "--schedule",
                    str(sched_file),
                    "--tokenizer",
                    str(tok_path),
                    "--prompt",
                    "Setun",
                    "--turn",
                    "fast",
                    "--tokens",
                    "2",
                ]
            )
            == 0
        )
    assert "\n" in out_t.getvalue().strip("\n")
