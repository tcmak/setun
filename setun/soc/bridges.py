"""Protocol-level DRAM & SoC control bridges and attachment helpers (Tasks 7.3c & 7.3d / ADR-016).

Isolates FPGA memory-controller and HPS bridge handshakes into reusable protocol adapters so Setun
never accumulates O(N) board-specific hacks:
  1. WishboneBurstToAvalonMM      — Altera/Intel hard SDRAM & EMIF ports (e.g. Cyclone V f2sdram)
  2. AvalonMMSlaveToWishboneMaster — Altera/Intel HPS lightweight Avalon-MM CSR slave (lwhps2fpga)
  3. WishboneBurstToLiteDRAM      — Lattice/soft LiteDRAM native ports (e.g. ECPIX-5 DDR3)
  4. attach_ternary_accel()       — Vendor-agnostic SoC mounting helper for any LiteX board
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from litex.soc.interconnect import wishbone
from migen import Array, Case, ClockSignal, Constant, If, Instance, Module, Mux, Replicate, Signal
from migen.genlib.fifo import SyncFIFOBuffered

from setun.soc.ternary_accel import TernaryAccel

if TYPE_CHECKING:
    from litex.soc.integration.soc_core import SoCCore

_CTI_BURST_INC = 0b010


class WishboneBurstToAvalonMM(Module):
    """Pipelined Wishbone B4 (CTI=0b010) slave to Avalon-MM burst master bridge.

    Converts incrementing Wishbone read bursts into pipelined multi-beat Avalon-MM
    read bursts (`burstcount = burst_words`) buffered in a synchronous FIFO so
    15-25 cycle SDRAM controller latencies are hidden behind continuous 1-word/cycle
    streaming, with optional `base_word_offset` + `window_words` confinement so DMA
    is hardware-fenced to reserved physical DDR (e.g. upper 512 MiB `0x2000_0000` on
    DE10-Nano without ever touching Linux kernel RAM at `0x0000_0000`).
    """

    def __init__(
        self,
        *,
        address_bits: int = 28,
        base_word_offset: int = 0,
        window_words: int | None = None,
        burst_words: int = 16,
        max_inflight_words: int = 48,
        fifo_depth: int = 128,
        instantiate_hps_macro: bool = True,
        clk_domain: str = "sys",
    ) -> None:
        if not (1 <= burst_words <= 128):
            raise ValueError("burst_words must be in [1, 128] for 8-bit Avalon burstcount.")
        if max_inflight_words + burst_words > fifo_depth:
            raise ValueError("fifo_depth must be >= max_inflight_words + burst_words.")
        total_space_words = 1 << address_bits
        if base_word_offset < 0 or base_word_offset >= total_space_words:
            raise ValueError(
                f"base_word_offset ({base_word_offset:#x}) out of [0, {total_space_words:#x})."
            )
        eff_window_words = (
            (total_space_words - base_word_offset) if window_words is None else int(window_words)
        )
        if eff_window_words < 2 or (eff_window_words & (eff_window_words - 1)) != 0:
            raise ValueError(f"window_words ({eff_window_words:#x}) must be a power of two >= 2.")
        if base_word_offset + eff_window_words > total_space_words:
            raise ValueError(
                f"base_word_offset + window_words ({base_word_offset + eff_window_words:#x}) "
                f"exceeds 2^address_bits ({total_space_words:#x})."
            )

        win_bits = int(math.log2(eff_window_words))
        self.base_word_offset = base_word_offset
        self.window_words = eff_window_words

        self.bus = wb = wishbone.Interface(
            data_width=32, address_width=32, addressing="word", bursting=True
        )
        self.av_addr = av_addr = Signal(address_bits)
        self.av_burstcount = av_burstcount = Signal(8)
        self.av_byteenable = av_byteenable = Signal(4)
        self.av_read = av_read = Signal()
        self.av_write = av_write = Signal()
        self.av_wdata = av_wdata = Signal(32)
        self.av_rdata = av_rdata = Signal(32)
        self.av_rvalid = av_rvalid = Signal()
        self.av_waitreq = av_waitreq = Signal()

        self.submodules.rdata_fifo = rdata_fifo = SyncFIFOBuffered(width=32, depth=fifo_depth)

        # Classic single-word states: 0=IDLE, 1=CMD, 2=RWAIT, 3=ACK
        s_state = Signal(2)
        s_aborted = Signal()
        lat_we = Signal()
        lat_addr = Signal(win_bits)
        lat_wdata = Signal(32)
        lat_sel = Signal(4)
        single_rdata_r = Signal(32)

        prefetch_active = Signal()
        warm = Signal()
        flushing = Signal()
        issue_addr = Signal(win_bits)
        head_addr = Signal(win_bits)
        local_addr = Signal(win_bits)
        inflight_beats = Signal(max=fifo_depth + burst_words + 2)

        rem_to_top = Signal(win_bits + 1)
        cmd_burst = Signal(8)
        room_ok = Signal()
        want_more = Signal()
        pf_beat_fire = Signal()
        burst_cmd_acc = Signal()
        burst_rv_dec = Signal()
        inflight_next = Signal(len(inflight_beats))
        reserved_words = Signal(max=fifo_depth + burst_words + 4)
        fifo_pop = Signal()
        flushing_drop = Signal()
        reserved_next = Signal(len(reserved_words))

        # 2-entry registered Avalon-MM command slice decoupling combinational FIFO/WB control
        # from the fixed Cyclone V HPS f2sdram hard macro (`cmd_valid_0` setup path).
        br_cmd_valid = Signal()
        br_cmd_ready = Signal()
        br_cmd_write = Signal()
        br_cmd_addr = Signal(address_bits)
        br_cmd_burst = Signal(8)
        br_cmd_be = Signal(4)
        br_cmd_wdata = Signal(32)
        cmd_up_fire = Signal()
        cmd_ds_fire = Signal()

        cmd_pipe_v = Signal()
        cmd_pipe_wr = Signal(reset_less=True)
        cmd_pipe_addr = Signal(address_bits, reset_less=True)
        cmd_pipe_burst = Signal(8, reset_less=True)
        cmd_pipe_be = Signal(4, reset_less=True)
        cmd_pipe_wdata = Signal(32, reset_less=True)

        cmd_skid_v = Signal()
        cmd_skid_wr = Signal(reset_less=True)
        cmd_skid_addr = Signal(address_bits, reset_less=True)
        cmd_skid_burst = Signal(8, reset_less=True)
        cmd_skid_be = Signal(4, reset_less=True)
        cmd_skid_wdata = Signal(32, reset_less=True)

        self.comb += [
            local_addr.eq(Mux(prefetch_active, issue_addr, lat_addr)),
            rem_to_top.eq(eff_window_words - issue_addr),
            cmd_burst.eq(Mux(rem_to_top < burst_words, rem_to_top[:8], burst_words)),
            room_ok.eq((burst_words > 1) & (reserved_words <= max_inflight_words)),
            want_more.eq(
                prefetch_active
                & wb.cyc
                & wb.stb
                & (~wb.we)
                & (wb.cti == _CTI_BURST_INC)
                & room_ok
                & (cmd_burst != 0)
            ),
            pf_beat_fire.eq(prefetch_active & wb.cyc & wb.stb & rdata_fifo.readable),
            wb.ack.eq(Mux(prefetch_active, pf_beat_fire, (s_state == 3) & wb.cyc & (~s_aborted))),
            wb.dat_r.eq(Mux(prefetch_active, rdata_fifo.dout, single_rdata_r)),
            rdata_fifo.din.eq(av_rdata),
            rdata_fifo.we.eq((prefetch_active | warm) & av_rvalid),
            rdata_fifo.re.eq(Mux(flushing, rdata_fifo.readable, pf_beat_fire)),
            br_cmd_valid.eq(Mux(prefetch_active, want_more, s_state == 1)),
            br_cmd_write.eq((~prefetch_active) & lat_we),
            br_cmd_addr.eq(Constant(base_word_offset, address_bits) + local_addr),
            br_cmd_burst.eq(Mux(prefetch_active, cmd_burst, Constant(1, 8))),
            br_cmd_be.eq(Mux(prefetch_active | (~lat_we), Constant(0xF, 4), lat_sel)),
            br_cmd_wdata.eq(lat_wdata),
            br_cmd_ready.eq(~cmd_skid_v),
            cmd_up_fire.eq(br_cmd_valid & br_cmd_ready),
            cmd_ds_fire.eq(cmd_pipe_v & (~av_waitreq)),
            av_addr.eq(cmd_pipe_addr),
            av_burstcount.eq(cmd_pipe_burst),
            av_byteenable.eq(cmd_pipe_be),
            av_wdata.eq(cmd_pipe_wdata),
            av_write.eq(cmd_pipe_v & cmd_pipe_wr),
            av_read.eq(cmd_pipe_v & (~cmd_pipe_wr)),
            burst_cmd_acc.eq(prefetch_active & want_more & br_cmd_ready),
            burst_rv_dec.eq((prefetch_active | warm | flushing) & av_rvalid),
            inflight_next.eq(
                inflight_beats + Mux(burst_cmd_acc, cmd_burst, 0) - Mux(burst_rv_dec, 1, 0)
            ),
            fifo_pop.eq(rdata_fifo.re & rdata_fifo.readable),
            flushing_drop.eq(flushing & (~(prefetch_active | warm)) & av_rvalid),
            reserved_next.eq(
                reserved_words + Mux(burst_cmd_acc, cmd_burst, 0) - fifo_pop - flushing_drop
            ),
        ]

        self.sync += [
            inflight_beats.eq(inflight_next),
            reserved_words.eq(reserved_next),
            If(
                cmd_up_fire & (~cmd_ds_fire),
                If(
                    ~cmd_pipe_v,
                    cmd_pipe_v.eq(1),
                    cmd_pipe_wr.eq(br_cmd_write),
                    cmd_pipe_addr.eq(br_cmd_addr),
                    cmd_pipe_burst.eq(br_cmd_burst),
                    cmd_pipe_be.eq(br_cmd_be),
                    cmd_pipe_wdata.eq(br_cmd_wdata),
                ).Else(
                    cmd_skid_v.eq(1),
                    cmd_skid_wr.eq(br_cmd_write),
                    cmd_skid_addr.eq(br_cmd_addr),
                    cmd_skid_burst.eq(br_cmd_burst),
                    cmd_skid_be.eq(br_cmd_be),
                    cmd_skid_wdata.eq(br_cmd_wdata),
                ),
            )
            .Elif(
                (~cmd_up_fire) & cmd_ds_fire,
                If(
                    cmd_skid_v,
                    cmd_pipe_wr.eq(cmd_skid_wr),
                    cmd_pipe_addr.eq(cmd_skid_addr),
                    cmd_pipe_burst.eq(cmd_skid_burst),
                    cmd_pipe_be.eq(cmd_skid_be),
                    cmd_pipe_wdata.eq(cmd_skid_wdata),
                    cmd_skid_v.eq(0),
                ).Else(cmd_pipe_v.eq(0)),
            )
            .Elif(
                cmd_up_fire & cmd_ds_fire,
                If(
                    cmd_skid_v,
                    cmd_pipe_wr.eq(cmd_skid_wr),
                    cmd_pipe_addr.eq(cmd_skid_addr),
                    cmd_pipe_burst.eq(cmd_skid_burst),
                    cmd_pipe_be.eq(cmd_skid_be),
                    cmd_pipe_wdata.eq(cmd_skid_wdata),
                    cmd_skid_wr.eq(br_cmd_write),
                    cmd_skid_addr.eq(br_cmd_addr),
                    cmd_skid_burst.eq(br_cmd_burst),
                    cmd_skid_be.eq(br_cmd_be),
                    cmd_skid_wdata.eq(br_cmd_wdata),
                ).Else(
                    cmd_pipe_wr.eq(br_cmd_write),
                    cmd_pipe_addr.eq(br_cmd_addr),
                    cmd_pipe_burst.eq(br_cmd_burst),
                    cmd_pipe_be.eq(br_cmd_be),
                    cmd_pipe_wdata.eq(br_cmd_wdata),
                ),
            ),
            If(burst_cmd_acc, issue_addr.eq(issue_addr + cmd_burst)),
            If(pf_beat_fire, head_addr.eq(head_addr + 1)),
            If(
                prefetch_active,
                If(
                    pf_beat_fire & (wb.cti != _CTI_BURST_INC),
                    prefetch_active.eq(0),
                    warm.eq(1),
                ).Elif(
                    ~wb.cyc,
                    prefetch_active.eq(0),
                    flushing.eq(1),
                ),
            )
            .Elif(
                warm,
                If(
                    (inflight_next == 0) & (~rdata_fifo.readable),
                    warm.eq(0),
                ).Elif(
                    wb.cyc & wb.stb,
                    If(
                        (~wb.we) & (wb.cti == _CTI_BURST_INC) & (wb.adr[:win_bits] == head_addr),
                        warm.eq(0),
                        prefetch_active.eq(1),
                    ).Else(
                        warm.eq(0),
                        flushing.eq(1),
                    ),
                ),
            )
            .Elif(
                flushing,
                If((inflight_next == 0) & (~rdata_fifo.readable), flushing.eq(0)),
            )
            .Elif(
                s_state == 0,
                s_aborted.eq(0),
                If(
                    wb.cyc & wb.stb,
                    If(
                        (burst_words > 1) & (~wb.we) & (wb.cti == _CTI_BURST_INC),
                        prefetch_active.eq(1),
                        issue_addr.eq(wb.adr[:win_bits]),
                        head_addr.eq(wb.adr[:win_bits]),
                    ).Else(
                        lat_we.eq(wb.we),
                        lat_addr.eq(wb.adr[:win_bits]),
                        lat_wdata.eq(wb.dat_w),
                        lat_sel.eq(wb.sel),
                        s_state.eq(1),
                    ),
                ),
            )
            .Elif(
                s_state == 1,
                If(~wb.cyc, s_aborted.eq(1)),
                If(
                    br_cmd_ready,
                    s_state.eq(Mux(lat_we, Mux((~wb.cyc) | s_aborted, 0, 3), 2)),
                ),
            )
            .Elif(
                s_state == 2,
                If(~wb.cyc, s_aborted.eq(1)),
                If(
                    av_rvalid,
                    single_rdata_r.eq(av_rdata),
                    s_state.eq(Mux((~wb.cyc) | s_aborted, 0, 3)),
                ),
            )
            .Else(
                s_state.eq(0),
                s_aborted.eq(0),
            ),
        ]

        if instantiate_hps_macro:
            self.specials += Instance(
                "cyclonev_hps_interface_fpga2sdram",
                i_clk=ClockSignal(clk_domain),
                i_address=av_addr,
                i_burstcount=av_burstcount,
                i_byteenable=av_byteenable,
                i_read=av_read,
                i_write=av_write,
                i_writedata=av_wdata,
                o_readdata=av_rdata,
                o_readdatavalid=av_rvalid,
                o_waitrequest=av_waitreq,
            )


class AvalonMMSlaveToWishboneMaster(Module):
    """32-bit Avalon-MM slave to LiteX Wishbone master CSR bridge (Task 7.3d / ADR-016).

    Exposes a LiteX SoC Wishbone bus window (e.g. Setun CSRs at `soc_base_addr = 0x0`)
    to an external Avalon-MM master such as Cyclone V's `lwhps2fpga` (`0xFF20_0000` via
    Platform Designer `altera_avalon_mm_bridge`), with non-posted write ordering and a
    hardware timeout watchdog so unmapped `/dev/mem` reads can never hang the HPS CPU.
    """

    def __init__(
        self,
        *,
        address_bits: int = 16,
        soc_base_addr: int = 0x0000_0000,
        timeout_cycles: int = 4096,
    ) -> None:
        if not (1 <= address_bits <= 30):
            raise ValueError(f"address_bits must be in [1, 30], got {address_bits}.")
        if (soc_base_addr & 0x3) != 0 or soc_base_addr < 0:
            raise ValueError(
                f"soc_base_addr ({soc_base_addr:#x}) must be non-negative and 4-byte aligned."
            )
        if timeout_cycles < 4:
            raise ValueError(f"timeout_cycles must be >= 4, got {timeout_cycles}.")

        base_word = (soc_base_addr >> 2) & 0x3FFF_FFFF
        self.address_bits = address_bits
        self.soc_base_addr = soc_base_addr
        self.timeout_cycles = timeout_cycles

        self.av_addr = av_addr = Signal(address_bits)
        self.av_read = av_read = Signal()
        self.av_write = av_write = Signal()
        self.av_wdata = av_wdata = Signal(32)
        self.av_byteenable = av_byteenable = Signal(4, reset=0xF)
        self.av_rdata = av_rdata = Signal(32)
        self.av_rvalid = av_rvalid = Signal()
        self.av_waitreq = av_waitreq = Signal()

        self.wb = wb = wishbone.Interface(data_width=32, address_width=32, addressing="word")

        busy = Signal()
        lat_we = Signal()
        lat_addr = Signal(address_bits)
        lat_wdata = Signal(32)
        lat_sel = Signal(4)
        timer = Signal(max=timeout_cycles + 1)
        timed_out = Signal()
        wb_done = Signal()

        self.comb += [
            av_waitreq.eq(busy),
            timed_out.eq(timer == (timeout_cycles - 1)),
            wb_done.eq(wb.ack | wb.err | timed_out),
            wb.adr.eq(Constant(base_word, 30) + lat_addr),
            wb.dat_w.eq(lat_wdata),
            wb.sel.eq(lat_sel),
            wb.we.eq(lat_we),
            wb.cyc.eq(busy),
            wb.stb.eq(busy),
        ]

        self.sync += [
            av_rvalid.eq(0),
            If(
                ~busy,
                If(
                    av_write | av_read,
                    busy.eq(1),
                    lat_we.eq(av_write),
                    lat_addr.eq(av_addr),
                    lat_wdata.eq(av_wdata),
                    lat_sel.eq(av_byteenable),
                    timer.eq(0),
                ),
            ).Else(
                If(
                    wb_done,
                    busy.eq(0),
                    timer.eq(0),
                    If(
                        ~lat_we,
                        av_rdata.eq(Mux(wb.ack, wb.dat_r, Constant(0xDEADBEEF, 32))),
                        av_rvalid.eq(1),
                    ),
                ).Else(
                    timer.eq(timer + 1),
                )
            ),
        ]


class WishboneBurstToLiteDRAM(Module):
    """Pipelined Wishbone B4 (CTI=0b010) slave to LiteDRAMNativePort burst bridge.

    Queues up to `max_inflight_cmds` native DRAM read commands ahead of CAS latency,
    unpacks wide `port.rdata.data` (`32`/`64`/`128`/`256`-bit) into 1-word/cycle
    Wishbone beats, and preserves sequential prefetch state across adjacent bursts.
    """

    def __init__(
        self,
        port,
        *,
        base_address: int = 0x40000000,
        max_inflight_cmds: int = 12,
        fifo_depth: int = 32,
    ) -> None:
        dw = int(port.data_width)
        if dw < 32 or (dw & (dw - 1)) != 0:
            raise ValueError(f"port.data_width must be a power-of-two >= 32, got {dw}.")
        if max_inflight_cmds + 2 > fifo_depth:
            raise ValueError("fifo_depth must be >= max_inflight_cmds + 2.")

        ratio = dw // 32
        sub_bits = int(math.log2(ratio))
        naddr_bits = len(port.cmd.addr)
        waddr_bits = naddr_bits + sub_bits
        base_word = (int(base_address) >> 2) & 0x3FFFFFFF

        self.bus = wb = wishbone.Interface(
            data_width=32, address_width=32, addressing="word", bursting=True
        )
        self.submodules.raw_fifo = raw_fifo = SyncFIFOBuffered(width=dw, depth=fifo_depth)

        word_off = Signal(30)
        req_waddr = Signal(waddr_bits)
        req_naddr = Signal(naddr_bits)
        req_sub = Signal(max(sub_bits, 1))
        self.comb += [
            word_off.eq(wb.adr - base_word),
            req_waddr.eq(word_off[:waddr_bits]),
        ]
        if sub_bits > 0:
            self.comb += [
                req_naddr.eq(word_off[sub_bits : sub_bits + naddr_bits]),
                req_sub.eq(word_off[:sub_bits]),
            ]
        else:
            self.comb += [
                req_naddr.eq(word_off[:naddr_bits]),
                req_sub.eq(0),
            ]

        # Classic states: 0=IDLE, 1=CMD, 2=WDATA, 3=RWAIT, 4=ACK
        c_state = Signal(3)
        c_aborted = Signal()
        lat_we = Signal()
        lat_naddr = Signal(naddr_bits)
        lat_sub = Signal(max(sub_bits, 1))
        lat_wdata = Signal(32)
        lat_sel = Signal(4)
        single_rdata_r = Signal(32)

        prefetch_active = Signal()
        warm = Signal()
        flushing = Signal()
        issue_naddr = Signal(naddr_bits)
        head_waddr = Signal(waddr_bits)
        sub_ptr = Signal(max(sub_bits, 1))
        inflight_cmds = Signal(max=fifo_depth + 4)

        fifo_lanes = Array(raw_fifo.dout[32 * i : 32 * (i + 1)] for i in range(ratio))
        port_lanes = Array(port.rdata.data[32 * i : 32 * (i + 1)] for i in range(ratio))

        room_ok = Signal()
        want_cmd = Signal()
        pf_beat_fire = Signal()
        last_subword = Signal()
        pf_cmd_acc = Signal()
        pf_rv_dec = Signal()
        inflight_next = Signal(len(inflight_cmds))
        reserved_slots = Signal(max=fifo_depth + 4)
        fifo_pop = Signal()
        flushing_drop = Signal()
        reserved_next = Signal(len(reserved_slots))
        br_cmd_valid = Signal()
        br_cmd_ready = Signal()
        br_cmd_we = Signal()
        br_cmd_addr = Signal(naddr_bits)
        br_cmd_last = Signal()
        br_wdata_can_send = Signal()
        cmd_up_fire = Signal()
        cmd_ds_fire = Signal()
        cmd_pipe_v = Signal()
        cmd_pipe_we = Signal(reset_less=True)
        cmd_pipe_addr = Signal(naddr_bits, reset_less=True)
        cmd_pipe_last = Signal(reset_less=True)
        cmd_skid_v = Signal()
        cmd_skid_we = Signal(reset_less=True)
        cmd_skid_addr = Signal(naddr_bits, reset_less=True)
        cmd_skid_last = Signal(reset_less=True)

        self.comb += [
            room_ok.eq(reserved_slots < max_inflight_cmds),
            want_cmd.eq(
                prefetch_active & wb.cyc & wb.stb & (~wb.we) & (wb.cti == _CTI_BURST_INC) & room_ok
            ),
            pf_beat_fire.eq(prefetch_active & wb.cyc & wb.stb & raw_fifo.readable),
            last_subword.eq(1 if ratio == 1 else (sub_ptr == (ratio - 1))),
            wb.ack.eq(Mux(prefetch_active, pf_beat_fire, (c_state == 4) & wb.cyc & (~c_aborted))),
            wb.dat_r.eq(Mux(prefetch_active, fifo_lanes[sub_ptr], single_rdata_r)),
            raw_fifo.din.eq(port.rdata.data),
            raw_fifo.we.eq((prefetch_active | warm) & port.rdata.valid),
            raw_fifo.re.eq(Mux(flushing, raw_fifo.readable, pf_beat_fire & last_subword)),
            br_cmd_valid.eq(Mux(prefetch_active, want_cmd, c_state == 1)),
            br_cmd_we.eq(Mux(prefetch_active, 0, lat_we)),
            br_cmd_addr.eq(Mux(prefetch_active, issue_naddr, lat_naddr)),
            br_cmd_last.eq(~prefetch_active),
            br_cmd_ready.eq(~cmd_skid_v),
            br_wdata_can_send.eq(~cmd_pipe_v),
            cmd_up_fire.eq(br_cmd_valid & (~cmd_skid_v)),
            cmd_ds_fire.eq(cmd_pipe_v & port.cmd.ready),
            port.cmd.valid.eq(cmd_pipe_v),
            port.cmd.we.eq(cmd_pipe_we),
            port.cmd.addr.eq(cmd_pipe_addr),
            port.wdata.valid.eq((c_state == 2) & br_wdata_can_send),
            port.wdata.data.eq(Replicate(lat_wdata, ratio)),
            Case(lat_sub, {i: port.wdata.we.eq(lat_sel << (4 * i)) for i in range(ratio)}),
            port.rdata.ready.eq(prefetch_active | warm | flushing | (c_state == 3)),
            pf_cmd_acc.eq(prefetch_active & want_cmd & br_cmd_ready),
            pf_rv_dec.eq((prefetch_active | warm | flushing) & port.rdata.valid),
            inflight_next.eq(inflight_cmds + Mux(pf_cmd_acc, 1, 0) - Mux(pf_rv_dec, 1, 0)),
            fifo_pop.eq(raw_fifo.re & raw_fifo.readable),
            flushing_drop.eq(flushing & (~(prefetch_active | warm)) & port.rdata.valid),
            reserved_next.eq(reserved_slots + Mux(pf_cmd_acc, 1, 0) - fifo_pop - flushing_drop),
        ]
        if hasattr(port.cmd, "last"):
            self.comb += port.cmd.last.eq(cmd_pipe_last)

        self.sync += [
            inflight_cmds.eq(inflight_next),
            reserved_slots.eq(reserved_next),
            If(
                cmd_up_fire & (~cmd_ds_fire),
                If(
                    ~cmd_pipe_v,
                    cmd_pipe_v.eq(1),
                    cmd_pipe_we.eq(br_cmd_we),
                    cmd_pipe_addr.eq(br_cmd_addr),
                    cmd_pipe_last.eq(br_cmd_last),
                ).Else(
                    cmd_skid_v.eq(1),
                    cmd_skid_we.eq(br_cmd_we),
                    cmd_skid_addr.eq(br_cmd_addr),
                    cmd_skid_last.eq(br_cmd_last),
                ),
            )
            .Elif(
                (~cmd_up_fire) & cmd_ds_fire,
                If(
                    cmd_skid_v,
                    cmd_pipe_we.eq(cmd_skid_we),
                    cmd_pipe_addr.eq(cmd_skid_addr),
                    cmd_pipe_last.eq(cmd_skid_last),
                    cmd_skid_v.eq(0),
                ).Else(cmd_pipe_v.eq(0)),
            )
            .Elif(
                cmd_up_fire & cmd_ds_fire,
                If(
                    cmd_skid_v,
                    cmd_pipe_we.eq(cmd_skid_we),
                    cmd_pipe_addr.eq(cmd_skid_addr),
                    cmd_pipe_last.eq(cmd_skid_last),
                    cmd_skid_we.eq(br_cmd_we),
                    cmd_skid_addr.eq(br_cmd_addr),
                    cmd_skid_last.eq(br_cmd_last),
                ).Else(
                    cmd_pipe_we.eq(br_cmd_we),
                    cmd_pipe_addr.eq(br_cmd_addr),
                    cmd_pipe_last.eq(br_cmd_last),
                ),
            ),
            If(pf_cmd_acc, issue_naddr.eq(issue_naddr + 1)),
            If(
                pf_beat_fire,
                head_waddr.eq(head_waddr + 1),
                If(last_subword, sub_ptr.eq(0)).Else(sub_ptr.eq(sub_ptr + 1)),
            ),
            If(
                prefetch_active,
                If(
                    pf_beat_fire & (wb.cti != _CTI_BURST_INC),
                    prefetch_active.eq(0),
                    warm.eq(1),
                ).Elif(
                    ~wb.cyc,
                    prefetch_active.eq(0),
                    flushing.eq(1),
                ),
            )
            .Elif(
                warm,
                If(
                    (inflight_next == 0) & (~raw_fifo.readable),
                    warm.eq(0),
                ).Elif(
                    wb.cyc & wb.stb,
                    If(
                        (~wb.we) & (wb.cti == _CTI_BURST_INC) & (req_waddr == head_waddr),
                        warm.eq(0),
                        prefetch_active.eq(1),
                    ).Else(
                        warm.eq(0),
                        flushing.eq(1),
                    ),
                ),
            )
            .Elif(
                flushing,
                If((inflight_next == 0) & (~raw_fifo.readable), flushing.eq(0)),
            )
            .Elif(
                c_state == 0,
                c_aborted.eq(0),
                If(
                    wb.cyc & wb.stb,
                    If(
                        (~wb.we) & (wb.cti == _CTI_BURST_INC),
                        prefetch_active.eq(1),
                        issue_naddr.eq(req_naddr),
                        head_waddr.eq(req_waddr),
                        sub_ptr.eq(req_sub),
                    ).Else(
                        lat_we.eq(wb.we),
                        lat_naddr.eq(req_naddr),
                        lat_sub.eq(req_sub),
                        lat_wdata.eq(wb.dat_w),
                        lat_sel.eq(wb.sel),
                        c_state.eq(1),
                    ),
                ),
            )
            .Elif(
                c_state == 1,
                If(~wb.cyc, c_aborted.eq(1)),
                If(br_cmd_ready, c_state.eq(Mux(lat_we, 2, 3))),
            )
            .Elif(
                c_state == 2,
                If(~wb.cyc, c_aborted.eq(1)),
                If(
                    (br_wdata_can_send & port.wdata.ready),
                    c_state.eq(Mux((~wb.cyc) | c_aborted, 0, 4)),
                ),
            )
            .Elif(
                c_state == 3,
                If(~wb.cyc, c_aborted.eq(1)),
                If(
                    port.rdata.valid,
                    single_rdata_r.eq(port_lanes[lat_sub]),
                    c_state.eq(Mux((~wb.cyc) | c_aborted, 0, 4)),
                ),
            )
            .Else(
                c_state.eq(0),
                c_aborted.eq(0),
            ),
        ]


def attach_ternary_accel(
    soc: SoCCore,
    *,
    rows: int = 4,
    lanes: int = 64,
    group_size: int = 128,
    beat_bits: int = 256,
    max_k: int = 2048,
    max_rows: int = 2048,
    master_name: str = "ternary_accel_dma",
) -> TernaryAccel:
    """Mount vendor-agnostic TernaryAccel onto any LiteX SoCCore (Tier-1 or BYO board)."""
    accel = TernaryAccel(
        rows=rows,
        lanes=lanes,
        group_size=group_size,
        beat_bits=beat_bits,
        max_k=max_k,
        max_rows=max_rows,
    )
    soc.ternary_accel = accel
    soc.bus.add_master(name=master_name, master=accel.dma_wb)
    return accel
