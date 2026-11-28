"""TDD tests for Task 6.3 FPGA fit, sync-BRAM inference, and >= 100 MHz timing closure."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from migen.fhdl import verilog

from setun.accelerators.group_scale import GroupAccumulateScale, TernaryRow
from setun.accelerators.tile import TernaryTile
from setun.ref.ops import row_dot, ternary_dot
from tests.sim_helper import run_migen_sim


def _pack_trits(trits: np.ndarray) -> int:
    cmap = {0: 0b00, 1: 0b01, -1: 0b10}
    out = 0
    for i, t in enumerate(trits):
        out |= cmap[int(t)] << (2 * i)
    return out


def _pack_acts(acts: np.ndarray) -> int:
    out = 0
    for i, a in enumerate(acts):
        out |= (int(a) & 0xFF) << (8 * i)
    return out


@pytest.mark.parametrize("k,group_size,lanes,shift", [(16, 16, 16, 3), (129, 64, 16, 4)])
def test_pipelined_group_acc_and_row_parity_with_bubbles(
    k: int, group_size: int, lanes: int, shift: int
) -> None:
    """Verify pipelined GroupAccumulateScale & TernaryRow under bubbles and 1-beat rows."""
    rng = np.random.default_rng(6300 + k + group_size + lanes)
    n_rows = 8
    n_groups = (k + group_size - 1) // group_size
    k_pad = n_groups * group_size
    bpg = group_size // lanes
    total_beats = n_groups * bpg

    for mode in ("acc", "row"):
        dut = (
            GroupAccumulateScale(group_size=group_size, lanes=lanes, shift=shift, pipelined=True)
            if mode == "acc"
            else TernaryRow(group_size=group_size, lanes=lanes, shift=shift, pipelined=True)
        )
        assert dut.latency >= 3

        expected_rows: list[int] = []
        beats: list[tuple[int, int, int, int, int]] = []
        for r_idx in range(n_rows):
            w = rng.choice([-1, 0, 1], size=k).astype(np.int8)
            x = rng.integers(-128, 128, size=k, dtype=np.int8)
            s = rng.integers(0, 65536, size=n_groups, dtype=np.uint16)
            expected_rows.append(row_dot(w, x, s, group_size=group_size, lanes=lanes, shift=shift))
            wp = np.zeros(k_pad, dtype=np.int8)
            xp = np.zeros(k_pad, dtype=np.int8)
            wp[:k] = w
            xp[:k] = x
            if r_idx % 2 == 1:
                beats.append((0, 0, 0, 0xFFFF, 1))
            for b in range(total_beats):
                if b > 0 and (b + r_idx) % 3 == 0:
                    beats.append((0, 0, 0, 0xFFFF, 1))
                ws = wp[b * lanes : (b + 1) * lanes]
                xs = xp[b * lanes : (b + 1) * lanes]
                last = 1 if b == total_beats - 1 else 0
                if mode == "acc":
                    beats.append((1, ternary_dot(ws, xs), 0, int(s[b // bpg]), last))
                else:
                    beats.append((1, _pack_trits(ws), _pack_acts(xs), int(s[b // bpg]), last))
        for _ in range(dut.latency + 6):
            beats.append((0, 0, 0, 0, 0))

        got_rows: list[int] = []

        def tb(dut=dut, beats=beats, got_rows=got_rows, mode=mode):
            for v, a0, a1, sc, last in beats:
                if (yield dut.out_valid) == 1:
                    got_rows.append((yield dut.result))
                if mode == "acc":
                    yield dut.dot_in.eq(a0)
                else:
                    yield dut.trits_packed.eq(a0)
                    yield dut.acts_packed.eq(a1)
                yield dut.scale_u16.eq(sc)
                yield dut.in_valid.eq(v)
                yield dut.row_last.eq(last)
                yield

        run_migen_sim(dut, tb)
        assert got_rows == expected_rows


def test_tile_pipelined_1beat_stripes_with_stalls() -> None:
    """Verify TernaryTile handles back-to-back 1-beat stripes under downstream stalls."""
    rows, lanes, group_size, n_rows, shift = 4, 16, 16, 10, 3
    rng = np.random.default_rng(6301)
    w = rng.choice([-1, 0, 1], size=(n_rows, lanes)).astype(np.int8)
    x = rng.integers(-128, 128, size=lanes, dtype=np.int8)
    s = rng.integers(0, 65536, size=(n_rows, 1), dtype=np.uint16)
    expected = [
        row_dot(w[r], x, s[r], group_size=group_size, lanes=lanes, shift=shift)
        for r in range(n_rows)
    ]

    dut = TernaryTile(rows=rows, lanes=lanes, group_size=group_size, max_k=64)
    assert dut.row_latency >= 6
    dut._fragment.clock_domains.clear()

    stripes = []
    for base in range(0, n_rows, rows):
        t_cat = 0
        s_cat = 0
        for r in range(rows):
            if base + r < n_rows:
                t_cat |= _pack_trits(w[base + r]) << (r * 2 * lanes)
                s_cat |= int(s[base + r, 0]) << (r * 16)
        stripes.append((t_cat, s_cat))

    got: list[tuple[int, int, int]] = []

    def tb():
        yield dut.shift.eq(shift)
        yield dut.num_rows.eq(n_rows)
        yield dut.act_wr_addr.eq(0)
        yield dut.act_wr_data.eq(_pack_acts(x))
        yield dut.act_wr_en.eq(1)
        yield
        yield dut.act_wr_en.eq(0)

        s_idx = 0
        cyc = 0
        while len(got) < n_rows and cyc < 400:
            rdy = 1 if (cyc % 3 != 1) else 0
            yield dut.source.ready.eq(rdy)
            if s_idx < len(stripes) and (cyc % 4 != 2):
                yield dut.sink.trits.eq(stripes[s_idx][0])
                yield dut.sink.scales.eq(stripes[s_idx][1])
                yield dut.sink.last.eq(1)
                yield dut.sink.valid.eq(1)
            else:
                yield dut.sink.valid.eq(0)
            yield
            if (yield dut.sink.valid) and (yield dut.sink.ready):
                s_idx += 1
            if (yield dut.source.valid) and (yield dut.source.ready):
                got.append(
                    (
                        (yield dut.source.row_idx),
                        (
                            (yield dut.source.result) - (1 << 48)
                            if (yield dut.source.result) >= (1 << 47)
                            else (yield dut.source.result)
                        ),
                        (yield dut.source.last),
                    )
                )
            cyc += 1

    run_migen_sim(dut, tb)
    assert [g[0] for g in got] == list(range(n_rows))
    assert [g[1] for g in got] == expected
    assert [g[2] for g in got] == [1 if i == n_rows - 1 else 0 for i in range(n_rows)]


@pytest.mark.slow
def test_tile_sync_act_bram_and_lut_reduction() -> None:
    """Verify TernaryTile infers sync DP16KD/M10K BRAM for act_mem with 0 async LUTRAM."""
    dut = TernaryTile(rows=2, lanes=64, group_size=128, max_k=2048)
    v_out = verilog.convert(dut, ios=dut.ios, name="tile_bram_chk")
    with tempfile.TemporaryDirectory() as td:
        vp = Path(td) / "tile.v"
        ej = Path(td) / "ecp5.json"
        cj = Path(td) / "cycv.json"
        v_out.write(str(vp))
        subprocess.run(
            [
                "yosys",
                "-q",
                "-p",
                f"read_verilog {vp}; synth_ecp5 -top tile_bram_chk -nodsp; "
                f"tee -q -o {ej} stat -json",
            ],
            check=True,
        )
        subprocess.run(
            [
                "yosys",
                "-q",
                "-p",
                f"read_verilog {vp}; synth_intel_alm -family cyclonev -top tile_bram_chk -nodsp; "
                f"tee -q -o {cj} stat -json",
            ],
            check=True,
        )
        ecells = json.loads(ej.read_text("utf-8"))["modules"]["\\tile_bram_chk"][
            "num_cells_by_type"
        ]
        ccells = json.loads(cj.read_text("utf-8"))["modules"]["\\tile_bram_chk"][
            "num_cells_by_type"
        ]
    assert ecells.get("DP16KD", 0) >= 1
    assert ecells.get("TRELLIS_DPR16X4", 0) == 0
    assert ecells.get("MULT18X18D", 0) == 0
    assert ecells.get("LUT4", 0) < 18000
    assert sum(v for k, v in ccells.items() if "M10K" in k) >= 1


@pytest.mark.slow
def test_requantize_lut_and_ooc_fmax_100mhz() -> None:
    """Verify pipelined Requantize uses < 2,500 LUT4s, 0 DSPs, and achieves >= 100 MHz."""
    from scripts.resource_report import run_requantize_characterization

    req_m = run_requantize_characterization(in_bits=48, out_bits=8, nodsp=True)
    assert req_m.ecp5_dsps == 0 and req_m.cyclonev_dsps == 0
    assert req_m.ecp5_lut4 < 2500
    assert req_m.ecp5_fmax_mhz >= 100.0


def test_ecpix5_board_report_100mhz_zero_negative_slack() -> None:
    """Verify committed ECPIX-5 utilization report meets >= 100 MHz with WNS >= 0 ns."""
    rep = json.loads(Path("reports/fpga_ecpix5.json").read_text("utf-8"))
    assert rep["nodsp"] is True
    assert rep["dsps"] == 0
    assert rep["dp16kd"] > 19
    assert rep["lut4"] < 35000
    assert rep["sys_target_mhz"] >= 100.0
    assert rep["sys_fmax_mhz"] >= 100.0
    assert rep["sys_wns_ns"] >= 0.0
    for clk_name, clk_info in rep["clocks"].items():
        assert clk_info["wns_ns"] >= 0.0, f"Negative slack on {clk_name}: {clk_info}"

    notes = Path("reports/timing_closure.md")
    assert notes.exists(), "Expected reports/timing_closure.md with critical-path notes"
    text = notes.read_text("utf-8")
    assert "100" in text and "DP16KD" in text
