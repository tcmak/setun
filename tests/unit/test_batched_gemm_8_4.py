"""Track E Part 1 tests: `tile_gemm_fast`, `TernaryTile` batching & Verilator RTL GEMM."""

from __future__ import annotations

import numpy as np
import pytest
from migen import run_simulation

from setun.accelerators.tile import TernaryTile
from setun.ref.format import pack_ternary_tensor
from setun.ref.m0 import build_toy_m0_model
from setun.ref.ops import tile_gemm_fast, tile_gemv_fast
from setun.runtime.driver import AccelDriver, AccelHardwareError, AsyncAccelDriver, RefBusBackend
from setun.runtime.m0_runner import open_m0_backend


def test_tile_gemm_fast_exactness_and_validation() -> None:
    rng = np.random.default_rng(1958)
    w = rng.choice([-1, 0, 1], size=(19, 192)).astype(np.int8)
    x = rng.integers(-127, 127, size=(6, 192), dtype=np.int16)
    s_uni = np.full((19, 3), 257, dtype=np.uint16)
    s_var = rng.integers(1, 1024, size=(19, 3), dtype=np.uint16)

    for s, sh in ((s_uni, 0), (s_uni, 8), (s_var, 0), (s_var, 7)):
        y_gemm = tile_gemm_fast(w, x, s, group_size=64, lanes=64, rows=4, shift=sh)
        y_ref = np.stack(
            [
                tile_gemv_fast(w, x[b], s, group_size=64, lanes=64, rows=4, shift=sh)
                for b in range(6)
            ]
        )
        assert np.array_equal(y_gemm, y_ref)

    w_odd = w[:, :150]
    x_odd = x[:, :150]
    y_odd = tile_gemm_fast(w_odd, x_odd, s_var, group_size=64, lanes=64, rows=4, shift=5)
    y_odd_ref = np.stack(
        [
            tile_gemv_fast(w_odd, x_odd[b], s_var, group_size=64, lanes=64, rows=4, shift=5)
            for b in range(6)
        ]
    )
    assert np.array_equal(y_odd, y_odd_ref)

    with pytest.raises(ValueError, match="rows >= 1"):
        tile_gemm_fast(w, x, s_uni, rows=0)
    with pytest.raises(ValueError, match="multiple of lanes"):
        tile_gemm_fast(w, x, s_uni, group_size=48, lanes=32, rows=4)
    with pytest.raises(ValueError, match="multiple of lanes"):
        tile_gemm_fast(w, x, s_uni, group_size=64, lanes=0, rows=4)
    with pytest.raises(ValueError, match="shift in"):
        tile_gemm_fast(w, x, s_uni, shift=31)
    with pytest.raises(ValueError, match="invalid weight shape"):
        tile_gemm_fast(
            np.zeros((0, 64), dtype=np.int8), x[:, :64], np.ones((0, 1), dtype=np.uint16)
        )
    with pytest.raises(ValueError, match="activation mismatch"):
        tile_gemm_fast(w, x[0], s_uni)
    with pytest.raises(ValueError, match="out of int8 range"):
        tile_gemm_fast(w, np.full((2, 192), 200, dtype=np.int16), s_uni)
    with pytest.raises(ValueError, match="invalid uint16"):
        tile_gemm_fast(w, x, np.ones((19, 2), dtype=np.uint16), group_size=64)


def test_migen_ternary_tile_batched_tail_stripes() -> None:
    rng = np.random.default_rng(7)
    rows, lanes, group_size, n_rows, bsz = 4, 16, 16, 5, 3
    w = rng.choice([-1, 0, 1], size=(n_rows, 32)).astype(np.int8)
    x = rng.integers(-100, 100, size=(bsz, 32), dtype=np.int8)
    s = rng.integers(10, 200, size=(n_rows, 2), dtype=np.uint16)
    expected = tile_gemm_fast(w, x, s, group_size=group_size, lanes=lanes, rows=rows, shift=4)

    dut = TernaryTile(rows=rows, lanes=lanes, group_size=group_size, max_k=64, max_batch=4)
    got = np.zeros((bsz, n_rows), dtype=np.int64)
    last_flags: list[tuple[int, int]] = []

    def pack_trits_16(vec: np.ndarray) -> int:
        enc = {0: 0, 1: 1, -1: 2}
        val = 0
        for idx, t in enumerate(vec.tolist()):
            val |= enc[int(t)] << (2 * idx)
        return val

    def pack_acts_16(vec: np.ndarray) -> int:
        return int.from_bytes(vec.astype(np.int8).tobytes(), "little")

    def sample_output():
        if (yield dut.source.valid):
            r_i = yield dut.source.row_idx
            t_i = yield dut.out_tok_idx
            raw = yield dut.source.result
            signed = raw - (1 << 48) if (raw & (1 << 47)) else raw
            got[t_i, r_i] = signed
            if (yield dut.source.last):
                last_flags.append((t_i, r_i))

    def tb():
        yield dut.clear.eq(1)
        yield
        yield dut.clear.eq(0)
        yield dut.shift.eq(4)
        yield dut.num_rows.eq(n_rows)
        yield dut.batch_m1.eq(bsz - 1)
        yield dut.source.ready.eq(1)

        for b in range(bsz):
            for sl in range(2):
                yield dut.act_wr_addr.eq(b * 2 + sl)
                yield dut.act_wr_data.eq(pack_acts_16(x[b, sl * 16 : (sl + 1) * 16]))
                yield dut.act_wr_en.eq(1)
                yield
        yield dut.act_wr_en.eq(0)
        yield

        for base_r in range(0, n_rows, rows):
            for _b in range(bsz):
                for sl in range(2):
                    t_cat, s_cat = 0, 0
                    for r in range(rows):
                        rr = base_r + r
                        if rr < n_rows:
                            t_cat |= pack_trits_16(w[rr, sl * 16 : (sl + 1) * 16]) << (r * 32)
                            s_cat |= int(s[rr, sl]) << (r * 16)
                    yield dut.sink.trits.eq(t_cat)
                    yield dut.sink.scales.eq(s_cat)
                    yield dut.sink.last.eq(1 if sl == 1 else 0)
                    if sl == 1:
                        yield dut.sink.valid.eq(0)
                        yield from sample_output()
                        yield
                        while not (yield dut.sink.ready):
                            yield from sample_output()
                            yield
                    yield dut.sink.valid.eq(1)
                    yield from sample_output()
                    yield
                    yield dut.sink.valid.eq(0)
        yield dut.sink.valid.eq(0)
        for _ in range(30):
            yield from sample_output()
            yield

    run_simulation(dut, tb())
    assert np.array_equal(got, expected)
    assert last_flags == [(bsz - 1, n_rows - 1)]


def test_ref_driver_batched_launch_reuse_and_errors() -> None:
    rng = np.random.default_rng(42)
    backend = RefBusBackend()
    drv = AccelDriver(AsyncAccelDriver(backend))
    g = backend.group_size
    n_rows, k_cols, bsz = 12, 2 * g, 8

    w = rng.choice([-1, 0, 1], size=(n_rows, k_cols)).astype(np.int8)
    s = rng.integers(1, 500, size=(n_rows, 2), dtype=np.uint16)
    packed = pack_ternary_tensor(w, s, group_size=g, shift=6)
    x = rng.integers(-120, 120, size=(bsz, k_cols), dtype=np.int8)

    base = backend.layout.main_ram_base
    w_addr = base + 0x1000
    s_addr = base + 0x4000
    a_addr = base + 0x8000
    o_addr = base + 0xC000
    drv.dma_write(w_addr, packed.packed_trits.tobytes())
    drv.dma_write(s_addr, packed.scales.astype("<u2").tobytes())
    drv.dma_write(a_addr, x.tobytes())

    drv.launch(
        num_rows=n_rows,
        k_cols=k_cols,
        group_size=g,
        shift=6,
        weight_addr=w_addr,
        scale_addr=s_addr,
        act_addr=a_addr,
        out_addr=o_addr,
        batch_size=bsz,
    )
    assert drv.wait() == n_rows
    y_b = np.frombuffer(drv.dma_read(o_addr, bsz * n_rows * 4), dtype="<i4").reshape(bsz, n_rows)

    # Second call hits unpack_cache + reuse_acts=True across all 8 tokens
    o2_addr = base + 0x10000
    drv.launch(
        num_rows=n_rows,
        k_cols=k_cols,
        group_size=g,
        shift=6,
        weight_addr=w_addr,
        scale_addr=s_addr,
        act_addr=0,
        out_addr=o2_addr,
        reuse_acts=True,
        batch_size=bsz,
    )
    drv.wait()
    y_reuse = np.frombuffer(drv.dma_read(o2_addr, bsz * n_rows * 4), dtype="<i4").reshape(
        bsz, n_rows
    )
    expected = tile_gemm_fast(
        w, x, s, group_size=g, lanes=backend.lanes, rows=backend.rows, shift=6
    )
    assert np.array_equal(y_b, expected)
    assert np.array_equal(y_reuse, expected)

    with pytest.raises(ValueError, match="batch_size must be in"):
        drv.launch(num_rows=4, k_cols=g, group_size=g, shift=0, batch_size=0)
    with pytest.raises(AccelHardwareError, match="ERR_ADDR_ALIGN"):
        drv.launch(
            num_rows=4,
            k_cols=g,
            group_size=g,
            shift=0,
            weight_addr=w_addr,
            scale_addr=s_addr,
            act_addr=a_addr,
            out_addr=o_addr,
            req_enable=True,
            batch_size=2,
        )
        drv.wait()
    drv.write_csr("ctrl", 0x2)
    with pytest.raises(AccelHardwareError, match="ERR_K"):
        drv.launch(
            num_rows=4,
            k_cols=backend.max_k,
            group_size=g,
            shift=0,
            weight_addr=w_addr,
            scale_addr=s_addr,
            act_addr=a_addr,
            out_addr=o_addr,
            batch_size=16,
        )
        drv.wait()


@pytest.mark.slow
def test_verilator_rtl_batched_gemm_parity_and_speedup() -> None:
    rng = np.random.default_rng(2026)
    toy = build_toy_m0_model()
    with open_m0_backend(toy, "sim") as drv:
        tile_info = drv.read_csr("tile_info")
        rows = tile_info & 0xFF
        lanes = (tile_info >> 8) & 0xFF
        g = (tile_info >> 16) & 0xFFFF
        base = drv.async_driver.layout.main_ram_base

        # 1) Tail-stripe correctness (n_rows = 6, batch_size = 5)
        n_tail, k_tail, b_tail = 6, 2 * g, 5
        w_t = rng.choice([-1, 0, 1], size=(n_tail, k_tail)).astype(np.int8)
        s_t = rng.integers(1, 400, size=(n_tail, 2), dtype=np.uint16)
        p_t = pack_ternary_tensor(w_t, s_t, group_size=g, shift=5)
        x_t = rng.integers(-120, 120, size=(b_tail, k_tail), dtype=np.int8)

        w_addr, s_addr, a_addr, o_addr = (
            base + 0x2000,
            base + 0x8000,
            base + 0xC000,
            base + 0x14000,
        )
        drv.dma_write(w_addr, p_t.packed_trits.tobytes())
        drv.dma_write(s_addr, p_t.scales.astype("<u2").tobytes())
        drv.dma_write(a_addr, x_t.tobytes())
        drv.launch(
            num_rows=n_tail,
            k_cols=k_tail,
            group_size=g,
            shift=5,
            weight_addr=w_addr,
            scale_addr=s_addr,
            act_addr=a_addr,
            out_addr=o_addr,
            batch_size=b_tail,
        )
        assert drv.wait() == n_tail
        y_rtl_tail = np.frombuffer(drv.dma_read(o_addr, b_tail * n_tail * 4), dtype="<i4").reshape(
            b_tail, n_tail
        )
        exp_tail = tile_gemm_fast(w_t, x_t, s_t, group_size=g, lanes=lanes, rows=rows, shift=5)
        assert np.array_equal(y_rtl_tail, exp_tail)

        # 2) Throughput & bus-beat speedup (n_rows = 64, k_cols = 4 * g, batch_size = 8)
        n_r, k_c, bsz = 64, 4 * g, 8
        w_m = rng.choice([-1, 0, 1], size=(n_r, k_c)).astype(np.int8)
        s_m = rng.integers(1, 512, size=(n_r, 4), dtype=np.uint16)
        p_m = pack_ternary_tensor(w_m, s_m, group_size=g, shift=7)
        x_m = rng.integers(-127, 127, size=(bsz, k_c), dtype=np.int8)

        drv.dma_write(w_addr, p_m.packed_trits.tobytes())
        drv.dma_write(s_addr, p_m.scales.astype("<u2").tobytes())

        single_cycles = 0
        single_beats = 0
        y_singles = []
        for b in range(bsz):
            drv.dma_write(a_addr, x_m[b].tobytes())
            drv.launch(
                num_rows=n_r,
                k_cols=k_c,
                group_size=g,
                shift=7,
                weight_addr=w_addr,
                scale_addr=s_addr,
                act_addr=a_addr,
                out_addr=o_addr,
                batch_size=1,
            )
            drv.wait()
            pm1 = drv.perf()
            single_cycles += pm1.cycles
            single_beats += pm1.bus_beats
            y_singles.append(np.frombuffer(drv.dma_read(o_addr, n_r * 4), dtype="<i4").copy())

        drv.dma_write(a_addr, x_m.tobytes())
        drv.launch(
            num_rows=n_r,
            k_cols=k_c,
            group_size=g,
            shift=7,
            weight_addr=w_addr,
            scale_addr=s_addr,
            act_addr=a_addr,
            out_addr=o_addr,
            batch_size=bsz,
        )
        drv.wait()
        pmb = drv.perf()
        y_batch = np.frombuffer(drv.dma_read(o_addr, bsz * n_r * 4), dtype="<i4").reshape(bsz, n_r)

        assert np.array_equal(y_batch, np.stack(y_singles))
        # On L=16 SimSoC (4 bus beats/slice vs 8 compute cycles), cycle speedup is ~3.16x
        # and bus-beat reduction is ~4.71x (on M1's L=64 it scales to >= 7x).
        assert single_cycles / pmb.cycles >= 3.0
        assert single_beats / pmb.bus_beats >= 4.5
