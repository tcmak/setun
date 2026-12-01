"""Task 7.3c unit & Verilator 20-cycle DRAM latency tests for setun/soc/bridges.py."""

from __future__ import annotations

from types import SimpleNamespace

import cocotb
import numpy as np
import pytest
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge
from litex.build.generic_platform import GenericPlatform
from litex.soc.integration.soc import SoCRegion
from litex.soc.integration.soc_core import SoCCore
from litex.soc.interconnect import wishbone
from migen import ClockDomain, If, Memory, Module, Mux, Signal
from migen.genlib.fifo import SyncFIFOBuffered

from setun.soc.bridges import (
    WishboneBurstToAvalonMM,
    WishboneBurstToLiteDRAM,
    attach_ternary_accel,
)
from tests.sim_helper import run_cocotb_verilator, run_migen_sim
from tests.unit.test_memory_tuning_7_3 import _random_proj, ternary_matvec_integer


class _DummyPlatform(GenericPlatform):
    def __init__(self) -> None:
        super().__init__("sim", [], [])


class _FakeLiteDRAMPort:
    def __init__(self, data_width: int = 128, address_width: int = 14) -> None:
        self.data_width = data_width
        self.address_width = address_width
        self.cmd = SimpleNamespace(
            valid=Signal(),
            ready=Signal(),
            we=Signal(),
            addr=Signal(address_width),
            last=Signal(),
        )
        self.wdata = SimpleNamespace(
            valid=Signal(),
            ready=Signal(),
            data=Signal(data_width),
            we=Signal(data_width // 8),
        )
        self.rdata = SimpleNamespace(
            valid=Signal(),
            ready=Signal(),
            data=Signal(data_width),
        )


class _AvalonLatencySDRAM(Module):
    """Behavioral Avalon-MM SDRAM with multi-command queue, 20-cycle CAS latency & LFSR stalls."""

    def __init__(
        self,
        bridge: WishboneBurstToAvalonMM,
        mem_init: list[int],
        *,
        latency: int = 20,
    ) -> None:
        addr_bits = len(bridge.av_addr)
        self.mem = mem = Memory(32, len(mem_init), init=mem_init)
        port = mem.get_port(write_capable=True, we_granularity=8)
        self.specials += mem, port

        # Command queue: we(1) + burst(8) + sel(4) + wdata(32) + addr(addr_bits)
        cmd_w = 1 + 8 + 4 + 32 + addr_bits
        self.submodules.cmd_q = cmd_q = SyncFIFOBuffered(width=cmd_w, depth=16)

        lfsr = Signal(16, reset=0xACE1)
        stall = Signal()
        self.sync += lfsr.eq((lfsr << 1)[:16] | (lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]))
        self.comb += [
            stall.eq(lfsr[:3] == 0b101),
            bridge.av_waitreq.eq((~cmd_q.writable) | stall),
            cmd_q.din.eq(
                (bridge.av_write << (cmd_w - 1))
                | (bridge.av_burstcount << (4 + 32 + addr_bits))
                | (bridge.av_byteenable << (32 + addr_bits))
                | (bridge.av_wdata << addr_bits)
                | bridge.av_addr
            ),
            cmd_q.we.eq((bridge.av_read | bridge.av_write) & (~bridge.av_waitreq)),
        ]

        q_addr = cmd_q.dout[:addr_bits]
        q_wdata = cmd_q.dout[addr_bits : addr_bits + 32]
        q_sel = cmd_q.dout[addr_bits + 32 : addr_bits + 36]
        q_burst = cmd_q.dout[addr_bits + 36 : addr_bits + 44]
        q_we = cmd_q.dout[cmd_w - 1]

        rd_rem = Signal(8)
        rd_ptr = Signal(addr_bits)
        rd_fire_s0 = Signal()
        rd_fire_s1 = Signal()

        pop_cmd = Signal()
        self.comb += [
            pop_cmd.eq((rd_rem == 0) & cmd_q.readable),
            cmd_q.re.eq(pop_cmd),
            port.adr.eq(Mux(rd_rem != 0, rd_ptr, q_addr)),
            port.dat_w.eq(q_wdata),
            *[port.we[i].eq(Mux(pop_cmd & q_we, q_sel[i], 0)) for i in range(4)],
            rd_fire_s0.eq((rd_rem != 0) | (pop_cmd & (~q_we))),
        ]
        self.sync += [
            rd_fire_s1.eq(rd_fire_s0),
            If(
                rd_rem != 0,
                rd_ptr.eq(rd_ptr + 1),
                rd_rem.eq(rd_rem - 1),
            ).Elif(
                pop_cmd & (~q_we) & (q_burst > 1),
                rd_ptr.eq(q_addr + 1),
                rd_rem.eq(q_burst - 1),
            ),
        ]

        # Shift register modeling SDRAM controller + CAS latency
        v_pipe = [Signal() for _ in range(latency)]
        d_pipe = [Signal(32) for _ in range(latency)]
        self.sync += [
            v_pipe[0].eq(rd_fire_s1),
            d_pipe[0].eq(port.dat_r),
            *[v_pipe[i].eq(v_pipe[i - 1]) for i in range(1, latency)],
            *[d_pipe[i].eq(d_pipe[i - 1]) for i in range(1, latency)],
        ]
        self.comb += [
            bridge.av_rvalid.eq(v_pipe[-1]),
            bridge.av_rdata.eq(d_pipe[-1]),
        ]


class _LiteDRAMLatencyModel(Module):
    """Behavioral LiteDRAMNativePort SDRAM with command queue, 20-cycle CAS latency & stalls."""

    def __init__(
        self, port: _FakeLiteDRAMPort, mem_words_32: list[int], *, latency: int = 20
    ) -> None:
        dw = port.data_width
        ratio = dw // 32
        nwords = (len(mem_words_32) + ratio - 1) // ratio
        wide_init = []
        for idx in range(nwords):
            val = 0
            for lane in range(ratio):
                w32 = (
                    mem_words_32[idx * ratio + lane]
                    if (idx * ratio + lane) < len(mem_words_32)
                    else 0
                )
                val |= (int(w32) & 0xFFFFFFFF) << (32 * lane)
            wide_init.append(val)

        self.mem = mem = Memory(dw, nwords, init=wide_init)
        mport = mem.get_port(write_capable=True, we_granularity=8)
        self.specials += mem, mport

        abits = port.address_width
        self.submodules.cmd_q = cmd_q = SyncFIFOBuffered(width=1 + abits, depth=32)

        lfsr = Signal(16, reset=0xBEEF)
        stall = Signal()
        self.sync += lfsr.eq((lfsr << 1)[:16] | (lfsr[15] ^ lfsr[13] ^ lfsr[12] ^ lfsr[10]))
        self.comb += [
            stall.eq(lfsr[:3] == 0b011),
            port.cmd.ready.eq(cmd_q.writable & (~stall)),
            cmd_q.din.eq((port.cmd.we << abits) | port.cmd.addr),
            cmd_q.we.eq(port.cmd.valid & port.cmd.ready),
        ]

        q_addr = cmd_q.dout[:abits]
        q_we = cmd_q.dout[abits]
        can_issue_wr = cmd_q.readable & q_we & port.wdata.valid
        can_issue_rd = cmd_q.readable & (~q_we)

        rd_s1 = Signal()
        self.comb += [
            port.wdata.ready.eq(cmd_q.readable & q_we),
            cmd_q.re.eq(can_issue_wr | can_issue_rd),
            mport.adr.eq(q_addr),
            mport.dat_w.eq(port.wdata.data),
            *[mport.we[i].eq(Mux(can_issue_wr, port.wdata.we[i], 0)) for i in range(dw // 8)],
        ]
        self.sync += rd_s1.eq(can_issue_rd)

        v_pipe = [Signal() for _ in range(latency)]
        d_pipe = [Signal(dw) for _ in range(latency)]
        self.sync += [
            v_pipe[0].eq(rd_s1),
            d_pipe[0].eq(mport.dat_r),
            *[v_pipe[i].eq(v_pipe[i - 1]) for i in range(1, latency)],
            *[d_pipe[i].eq(d_pipe[i - 1]) for i in range(1, latency)],
        ]
        self.comb += [
            port.rdata.valid.eq(v_pipe[-1]),
            port.rdata.data.eq(d_pipe[-1]),
        ]


class _BridgeBenchSoC(SoCCore):
    """Minimal LiteX SoC mounting TernaryAccel + chosen DRAM bridge + external host_wb master."""

    def __init__(
        self,
        *,
        mode: str,
        mem_init: list[int],
        burst_words: int = 16,
        litedram_dw: int = 128,
    ) -> None:
        platform = _DummyPlatform()
        self.clock_domains.cd_sys = ClockDomain("sys")
        super().__init__(
            platform=platform,
            clk_freq=int(100e6),
            cpu_type=None,
            integrated_rom_size=0,
            integrated_sram_size=0,
            integrated_main_ram_size=0,
            with_uart=False,
            csr_data_width=32,
            bus_bursting=True,
            ident_version=False,
        )
        self.cd_sys.clk.name_override = "sys_clk"
        self.cd_sys.rst.name_override = "sys_rst"
        self.host_wb = hwb = wishbone.Interface(data_width=32, address_width=32, addressing="word")
        self.h_adr = Signal(30, name_override="h_adr")
        self.h_dat_w = Signal(32, name_override="h_dat_w")
        self.h_dat_r = Signal(32, name_override="h_dat_r")
        self.h_sel = Signal(4, name_override="h_sel")
        self.h_cyc = Signal(name_override="h_cyc")
        self.h_stb = Signal(name_override="h_stb")
        self.h_ack = Signal(name_override="h_ack")
        self.h_we = Signal(name_override="h_we")
        self.comb += [
            hwb.adr.eq(self.h_adr),
            hwb.dat_w.eq(self.h_dat_w),
            self.h_dat_r.eq(hwb.dat_r),
            hwb.sel.eq(self.h_sel),
            hwb.cyc.eq(self.h_cyc),
            hwb.stb.eq(self.h_stb),
            self.h_ack.eq(hwb.ack),
            hwb.we.eq(self.h_we),
        ]
        self.bus.add_master("host_wb", hwb)

        ram_bytes = len(mem_init) * 4
        if mode == "avalon":
            addr_bits = int(np.ceil(np.log2(max(len(mem_init), 2))))
            self.submodules.dram_bridge = WishboneBurstToAvalonMM(
                address_bits=addr_bits,
                burst_words=burst_words,
                max_inflight_words=max(burst_words * 3, 4),
                fifo_depth=max(burst_words * 8, 32),
                instantiate_hps_macro=False,
            )
            self.submodules.sdram = _AvalonLatencySDRAM(self.dram_bridge, mem_init, latency=20)
        else:
            ratio = litedram_dw // 32
            nwords = (len(mem_init) + ratio - 1) // ratio
            abits = int(np.ceil(np.log2(max(nwords, 2))))
            ld_port = _FakeLiteDRAMPort(data_width=litedram_dw, address_width=abits)
            self.submodules.dram_bridge = WishboneBurstToLiteDRAM(
                ld_port, base_address=0x40000000, max_inflight_cmds=12, fifo_depth=32
            )
            self.submodules.sdram = _LiteDRAMLatencyModel(ld_port, mem_init, latency=20)

        self.bus.add_slave(
            "main_ram",
            self.dram_bridge.bus,
            SoCRegion(origin=0x40000000, size=ram_bytes, mode="rwx"),
        )
        attach_ternary_accel(self, rows=4, lanes=64, group_size=128, max_k=512, max_rows=256)
        self.finalize()


def _build_gemv_fixture() -> tuple[list[int], np.ndarray, dict[str, int]]:
    rng = np.random.default_rng(7303)
    n_rows, k_cols, group_size = 128, 512, 128
    w_b, s_b, proj = _random_proj(rng, n_rows, k_cols, group_size)
    x_q = rng.integers(-120, 121, size=k_cols, dtype=np.int8)
    expected = ternary_matvec_integer(proj, x_q, lanes=64).astype("<i4")

    mem_bytes = bytearray(65536)
    w_off, s_off, a_off, o_off = 0x1000, 0x6000, 0x7000, 0x8000
    mem_bytes[w_off : w_off + len(w_b)] = w_b
    mem_bytes[s_off : s_off + len(s_b)] = s_b
    mem_bytes[a_off : a_off + k_cols] = x_q.tobytes()

    mem_words = np.frombuffer(mem_bytes, dtype="<u4").tolist()
    meta = {
        "n_rows": n_rows,
        "k_cols": k_cols,
        "group_size": group_size,
        "w_addr": 0x40000000 + w_off,
        "s_addr": 0x40000000 + s_off,
        "a_addr": 0x40000000 + a_off,
        "o_addr": 0x40000000 + o_off,
    }
    return mem_words, expected, meta


async def _wb_write(dut, byte_addr: int, val: int) -> None:
    dut.h_adr.value = (byte_addr >> 2) & 0x3FFFFFFF
    dut.h_dat_w.value = val & 0xFFFFFFFF
    dut.h_sel.value = 0xF
    dut.h_we.value = 1
    dut.h_cyc.value = 1
    dut.h_stb.value = 1
    while True:
        await RisingEdge(dut.sys_clk)
        if int(dut.h_ack.value) == 1:
            break
    dut.h_cyc.value = 0
    dut.h_stb.value = 0
    dut.h_we.value = 0
    await RisingEdge(dut.sys_clk)


async def _wb_read(dut, byte_addr: int) -> int:
    dut.h_adr.value = (byte_addr >> 2) & 0x3FFFFFFF
    dut.h_sel.value = 0xF
    dut.h_we.value = 0
    dut.h_cyc.value = 1
    dut.h_stb.value = 1
    while True:
        await RisingEdge(dut.sys_clk)
        if int(dut.h_ack.value) == 1:
            val = int(dut.h_dat_r.value)
            break
    dut.h_cyc.value = 0
    dut.h_stb.value = 0
    await RisingEdge(dut.sys_clk)
    return val


def _extract_csr_map() -> tuple[dict[str, int], dict[str, int]]:
    import json
    import re
    from pathlib import Path

    from litex.soc.integration import export

    soc = _BridgeBenchSoC(mode="avalon", mem_init=[0, 0, 0, 0])
    raw = json.loads(
        export.get_csr_json(
            soc=soc,
            csr_regions=soc.csr.regions,
            constants=soc.constants,
            mem_regions=soc.mem_regions,
        )
    )["csr_registers"]
    addrs = {
        k.removeprefix("ternary_accel_"): int(v["addr"])
        for k, v in raw.items()
        if k.startswith("ternary_accel_")
    }
    csr_h_path = Path(__file__).resolve().parents[2] / "reports" / "csr.h"
    offs = {
        m.group(1).lower(): int(m.group(2))
        for m in re.finditer(
            r"#define CSR_TERNARY_ACCEL_(\w+)_OFFSET (\d+)",
            csr_h_path.read_text(encoding="utf-8"),
        )
    }
    return addrs, offs


@cocotb.test()
async def _cocotb_run_bridge_soc(dut) -> None:
    cocotb.start_soon(Clock(dut.sys_clk, 10, units="ns").start())
    dut.sys_rst.value = 1
    dut.h_cyc.value = 0
    dut.h_stb.value = 0
    dut.h_we.value = 0
    await ClockCycles(dut.sys_clk, 5)
    dut.sys_rst.value = 0
    await ClockCycles(dut.sys_clk, 5)

    addrs, offs = _extract_csr_map()
    _, expected, meta = _build_gemv_fixture()

    cfg_word = (meta["n_rows"] << offs["cfg_num_rows"]) | (3 << offs["cfg_shift"])
    dim_word = (meta["group_size"] << offs["dim_k_group_size"]) | (
        meta["k_cols"] << offs["dim_k_k_cols"]
    )
    ctrl_start = (1 << offs["ctrl_enable"]) | (1 << offs["ctrl_start"])

    await _wb_write(dut, addrs["cfg"], cfg_word)
    await _wb_write(dut, addrs["dim_k"], dim_word)
    await _wb_write(dut, addrs["weight_addr"], meta["w_addr"])
    await _wb_write(dut, addrs["scale_addr"], meta["s_addr"])
    await _wb_write(dut, addrs["act_addr"], meta["a_addr"])
    await _wb_write(dut, addrs["out_addr"], meta["o_addr"])
    await _wb_write(dut, addrs["ctrl"], ctrl_start)

    for _ in range(400):
        await ClockCycles(dut.sys_clk, 250)
        st = await _wb_read(dut, addrs["status"])
        busy = (st >> offs["status_busy"]) & 0x1
        done = (st >> offs["status_done"]) & 0x1
        err = (st >> offs["status_error"]) & 0x1
        assert err == 0, f"TernaryAccel asserted status.error (status=0x{st:x})"
        if done == 1 and busy == 0:
            break
    else:
        st = await _wb_read(dut, addrs["status"])
        raise AssertionError(f"Timed out waiting for TernaryAccel (status=0x{st:x})")

    cycles = await _wb_read(dut, addrs["perf_cycles"])
    beats = await _wb_read(dut, addrs["perf_bus_beats"])
    util = beats / float(cycles)

    got = []
    for i in range(meta["n_rows"]):
        u32 = await _wb_read(dut, meta["o_addr"] + i * 4)
        got.append(np.int32(u32 if u32 < 0x80000000 else u32 - 0x100000000))
    np.testing.assert_array_equal(np.array(got, dtype="<i4"), expected)

    print(
        f"\n[7.3c Verilator 20-cyc DRAM Bridge] util={util:.2%} ({beats} beats / {cycles} cycles)"
    )
    assert util >= 0.70, f"Expected >= 70% bus util under 20-cyc DRAM latency, got {util:.2%}"


def test_bridge_guards_and_edge_cases_migen() -> None:
    """Verify constructor guards, mid-flight ~wb.cyc aborts, 0-latency & 32/64-bit LiteDRAM."""
    with pytest.raises(ValueError, match="burst_words"):
        WishboneBurstToAvalonMM(burst_words=0, instantiate_hps_macro=False)
    with pytest.raises(ValueError, match="fifo_depth"):
        WishboneBurstToAvalonMM(burst_words=32, max_inflight_words=128, fifo_depth=64)

    bad_port = _FakeLiteDRAMPort(data_width=48)
    with pytest.raises(ValueError, match="power-of-two"):
        WishboneBurstToLiteDRAM(bad_port)
    ok_port = _FakeLiteDRAMPort(data_width=64)
    with pytest.raises(ValueError, match="fifo_depth"):
        WishboneBurstToLiteDRAM(ok_port, max_inflight_cmds=16, fifo_depth=16)

    # Exercise Avalon 0-latency rvalid, mid-read abort, mid-burst abort, and warm drain
    av_dut = WishboneBurstToAvalonMM(
        address_bits=6,
        burst_words=4,
        max_inflight_words=8,
        fifo_depth=16,
        instantiate_hps_macro=False,
    )

    def _av_tb():
        # 1. 0-latency classic single read
        yield av_dut.bus.adr.eq(5)
        yield av_dut.bus.cyc.eq(1)
        yield av_dut.bus.stb.eq(1)
        yield av_dut.av_rvalid.eq(1)
        yield av_dut.av_rdata.eq(0x12345678)
        for _ in range(4):
            yield
            if (yield av_dut.bus.ack):
                assert (yield av_dut.bus.dat_r) == 0x12345678
                break
        yield av_dut.bus.cyc.eq(0)
        yield av_dut.bus.stb.eq(0)
        yield av_dut.av_rvalid.eq(0)
        yield

        # 2. Aborted classic single read (~wb.cyc drops while waiting for rvalid)
        yield av_dut.bus.adr.eq(6)
        yield av_dut.bus.cyc.eq(1)
        yield av_dut.bus.stb.eq(1)
        yield
        yield
        yield av_dut.bus.cyc.eq(0)
        yield av_dut.bus.stb.eq(0)
        yield
        yield av_dut.av_rvalid.eq(1)
        yield av_dut.av_rdata.eq(0xDEAD)
        yield
        assert (yield av_dut.bus.ack) == 0
        yield av_dut.av_rvalid.eq(0)
        yield

        # 3. Burst near top-of-memory clamping + mid-burst ~wb.cyc abort & flush
        yield av_dut.bus.adr.eq(62)
        yield av_dut.bus.cti.eq(0b010)
        yield av_dut.bus.cyc.eq(1)
        yield av_dut.bus.stb.eq(1)
        yield
        yield  # issues clamped 2-word burst (64 - 62 = 2)
        yield av_dut.bus.cyc.eq(0)
        yield av_dut.bus.stb.eq(0)
        for _ in range(2):
            yield av_dut.av_rvalid.eq(1)
            yield
        yield av_dut.av_rvalid.eq(0)
        for _ in range(4):
            yield

    run_migen_sim(av_dut, _av_tb)

    # Exercise 32-bit and 64-bit LiteDRAM ports + mid-command abort
    for dw in (32, 64):
        p = _FakeLiteDRAMPort(data_width=dw, address_width=8)
        ld = WishboneBurstToLiteDRAM(p, max_inflight_cmds=4, fifo_depth=16)

        def _ld_tb(p=p, ld=ld):
            yield p.cmd.ready.eq(1)
            yield p.wdata.ready.eq(1)
            yield ld.bus.adr.eq(0x10000001)
            yield ld.bus.we.eq(1)
            yield ld.bus.sel.eq(0xF)
            yield ld.bus.dat_w.eq(0xCAFEBABE)
            yield ld.bus.cyc.eq(1)
            yield ld.bus.stb.eq(1)
            for _ in range(6):
                yield
                if (yield ld.bus.ack):
                    break
            yield ld.bus.cyc.eq(0)
            yield ld.bus.stb.eq(0)
            yield

            # Aborted classic read
            yield ld.bus.we.eq(0)
            yield ld.bus.cyc.eq(1)
            yield ld.bus.stb.eq(1)
            yield
            yield
            yield ld.bus.cyc.eq(0)
            yield ld.bus.stb.eq(0)
            yield p.rdata.valid.eq(1)
            yield
            assert (yield ld.bus.ack) == 0
            yield p.rdata.valid.eq(0)
            yield

        run_migen_sim(ld, _ld_tb())


def test_de10nano_avalon_and_ecpix5_litedram_20cycle_latency_verilator() -> None:
    """Prove >= 70% bus util on DE10 Avalon & ECPIX-5 LiteDRAM at 20-cycle latency."""
    mem_words, _, _ = _build_gemv_fixture()

    for mode, bw, toplevel in (
        ("avalon", 16, "top_de10_burst16"),
        ("litedram", 16, "top_ecpix5_ld128"),
    ):
        soc = _BridgeBenchSoC(mode=mode, mem_init=mem_words, burst_words=bw, litedram_dw=128)
        ios = {
            soc.cd_sys.clk,
            soc.cd_sys.rst,
            soc.h_adr,
            soc.h_dat_w,
            soc.h_dat_r,
            soc.h_sel,
            soc.h_cyc,
            soc.h_stb,
            soc.h_ack,
            soc.h_we,
        }
        run_cocotb_verilator(
            soc,
            ios=ios,
            test_module="tests.unit.test_dram_bridges_7_3c",
            toplevel=toplevel,
            testcase="_cocotb_run_bridge_soc",
        )
