"""Task 7.3 TDD suite: burst streaming >= 70%, activation double-buffering/reuse, DDR model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from setun.ref.format import PackedTernaryTensor
from setun.ref.m0 import ternary_matvec_integer
from setun.runtime.driver import open_backend


def _random_proj(
    rng: np.random.Generator, n_rows: int, k_cols: int, group_size: int = 128, shift: int = 3
) -> tuple[bytes, bytes, PackedTernaryTensor]:
    n_groups = k_cols // group_size
    codes = rng.choice(np.array([0, 1, 2], dtype=np.uint8), size=(n_rows, k_cols))
    packed_bytes = (
        codes[:, 0::4] | (codes[:, 1::4] << 2) | (codes[:, 2::4] << 4) | (codes[:, 3::4] << 6)
    ).astype(np.uint8)
    scales = rng.integers(1, 400, size=(n_rows, n_groups), dtype=np.uint16)
    proj = PackedTernaryTensor(
        packed_trits=packed_bytes.reshape(-1),
        scales=scales,
        n_rows=n_rows,
        n_cols=k_cols,
        group_size=group_size,
        shift=shift,
    )
    return packed_bytes.tobytes(), scales.astype("<u2").tobytes(), proj


def test_ddr_bandwidth_model_and_report_exceeds_70pct() -> None:
    """Verify Task 7.3 analytical DDR3 burst/row-locality report sustains >= 70% bandwidth."""
    from setun.runtime.memory_budget import (
        compute_ddr_streaming_efficiency,
        render_bandwidth_tuning_markdown,
    )

    baseline = compute_ddr_streaming_efficiency(
        n_rows=4096,
        k_cols=1536,
        group_size=128,
        trit_burst_words=64,
        scale_burst_words=32,
        regslice_drops_cyc=True,
        reuse_shared_acts=False,
    )
    tuned = compute_ddr_streaming_efficiency(
        n_rows=4096,
        k_cols=1536,
        group_size=128,
        trit_burst_words=256,
        scale_burst_words=128,
        regslice_drops_cyc=False,
        reuse_shared_acts=True,
    )
    assert baseline.sustained_efficiency < 0.50
    assert tuned.sustained_efficiency >= 0.70
    md = render_bandwidth_tuning_markdown(baseline=baseline, tuned=tuned, sim_measured_util=0.92)
    assert "PASS" in md and "70.0%" in md


def test_double_buffered_and_reused_activations_ref_and_sim() -> None:
    """Verify 2-bank activation double-buffering and zero-DMA activation reuse on ref & sim."""
    rng = np.random.default_rng(7301)
    n_rows, k_cols, group_size = 64, 256, 128
    w0_b, s0_b, proj0 = _random_proj(rng, n_rows, k_cols, group_size)
    w1_b, s1_b, proj1 = _random_proj(rng, n_rows, k_cols, group_size)
    x_bank0 = rng.integers(-120, 121, size=k_cols, dtype=np.int8)
    x_bank1 = rng.integers(-120, 121, size=k_cols, dtype=np.int8)

    for backend in ("ref", "sim"):
        with open_backend(
            backend, rows=4, lanes=64, group_size=group_size, max_k=512, max_rows=256
        ) as drv:
            base = drv.main_ram_base
            w0_addr, s0_addr = base + 0x1000, base + 0x4000
            w1_addr, s1_addr = base + 0x5000, base + 0x8000
            a0_addr, a1_addr = base + 0x9000, base + 0x9800
            o_addr = base + 0xA000
            drv.dma_write(w0_addr, w0_b)
            drv.dma_write(s0_addr, s0_b)
            drv.dma_write(w1_addr, w1_b)
            drv.dma_write(s1_addr, s1_b)
            drv.dma_write(a0_addr, x_bank0.tobytes())
            drv.dma_write(a1_addr, x_bank1.tobytes())

            # 1. Load bank 0 and compute proj0; then reuse resident activations on proj1
            drv.launch(
                num_rows=n_rows,
                k_cols=k_cols,
                group_size=group_size,
                shift=3,
                weight_addr=w0_addr,
                scale_addr=s0_addr,
                act_addr=a0_addr,
                out_addr=o_addr,
                act_bank=0,
                reuse_acts=False,
            )
            drv.wait()
            p_full = drv.perf()
            got0 = np.frombuffer(drv.dma_read(o_addr, n_rows * 4), dtype="<i4")
            np.testing.assert_array_equal(
                got0, ternary_matvec_integer(proj0, x_bank0, lanes=64).astype("<i4")
            )

            drv.launch(
                num_rows=n_rows,
                k_cols=k_cols,
                group_size=group_size,
                shift=3,
                weight_addr=w1_addr,
                scale_addr=s1_addr,
                act_addr=0,
                out_addr=o_addr,
                act_bank=0,
                reuse_acts=True,
            )
            drv.wait()
            p_reuse = drv.perf()
            got1 = np.frombuffer(drv.dma_read(o_addr, n_rows * 4), dtype="<i4")
            np.testing.assert_array_equal(
                got1, ternary_matvec_integer(proj1, x_bank0, lanes=64).astype("<i4")
            )
            assert p_reuse.bus_beats == p_full.bus_beats - (k_cols // 4)

            # 2. Load bank 1 with x_bank1 without clobbering bank 0, then switch back to bank 0!
            drv.launch(
                num_rows=n_rows,
                k_cols=k_cols,
                group_size=group_size,
                shift=3,
                weight_addr=w0_addr,
                scale_addr=s0_addr,
                act_addr=a1_addr,
                out_addr=o_addr,
                act_bank=1,
                reuse_acts=False,
            )
            drv.wait()
            got_b1 = np.frombuffer(drv.dma_read(o_addr, n_rows * 4), dtype="<i4")
            np.testing.assert_array_equal(
                got_b1, ternary_matvec_integer(proj0, x_bank1, lanes=64).astype("<i4")
            )

            # Switch back to preserved bank 0 (act_addr=0 reloads bank 0 from BRAM without DDR DMA!)
            drv.launch(
                num_rows=n_rows,
                k_cols=k_cols,
                group_size=group_size,
                shift=3,
                weight_addr=w1_addr,
                scale_addr=s1_addr,
                act_addr=0,
                out_addr=o_addr,
                act_bank=0,
                reuse_acts=False,
            )
            drv.wait()
            got_b0_again = np.frombuffer(drv.dma_read(o_addr, n_rows * 4), dtype="<i4")
            np.testing.assert_array_equal(
                got_b0_again, ternary_matvec_integer(proj1, x_bank0, lanes=64).astype("<i4")
            )


def test_sim_soc_burst_streaming_exceeds_70pct_utilization() -> None:
    """Verify real Verilator SetunSimSoC sustains >= 70% bus utilization during tile streaming."""
    rng = np.random.default_rng(7302)
    n_rows, k_cols, group_size = 256, 1024, 128
    w_b, s_b, proj = _random_proj(rng, n_rows, k_cols, group_size)
    x_q = rng.integers(-127, 128, size=k_cols, dtype=np.int8)

    with open_backend(
        "sim", rows=4, lanes=64, group_size=group_size, max_k=1024, max_rows=512
    ) as drv:
        base = drv.main_ram_base
        w_addr, s_addr, a_addr, o_addr = (
            base + 0x1000,
            base + 0x20000,
            base + 0x24000,
            base + 0x25000,
        )
        drv.dma_write(w_addr, w_b)
        drv.dma_write(s_addr, s_b)
        drv.dma_write(a_addr, x_q.tobytes())
        drv.launch(
            num_rows=n_rows,
            k_cols=k_cols,
            group_size=group_size,
            shift=3,
            weight_addr=w_addr,
            scale_addr=s_addr,
            act_addr=a_addr,
            out_addr=o_addr,
        )
        drv.wait()
        perf = drv.perf()
        got = np.frombuffer(drv.dma_read(o_addr, n_rows * 4), dtype="<i4")
        np.testing.assert_array_equal(
            got, ternary_matvec_integer(proj, x_q, lanes=64).astype("<i4")
        )
        assert perf.bus_utilization >= 0.70, (
            f"Expected >= 70% streaming bus utilization, got {perf.bus_utilization:.2%} "
            f"({perf.bus_beats} beats / {perf.cycles} cycles)"
        )
        print(
            f"\n[Task 7.3 Verilator RTL] bus_util={perf.bus_utilization:.2%} "
            f"({perf.bus_beats} beats / {perf.cycles} cycles)"
        )
        with pytest.raises(ValueError, match="act_bank"):
            drv.launch(num_rows=4, k_cols=128, group_size=128, shift=0, act_bank=2)
    doc_txt = Path("docs/bandwidth_tuning.md").read_text(encoding="utf-8")
    assert "PASS" in doc_txt and "97.65%" in doc_txt
