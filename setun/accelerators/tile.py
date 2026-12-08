"""Multi-row TernaryTile GEMV engine with sync BRAM & pipelined datapath (Tasks 2.4 & 6.3)."""

from __future__ import annotations

from functools import reduce
from operator import or_

from litex.soc.interconnect import stream
from migen import Array, Case, ClockDomain, Constant, If, Memory, Module, Mux, ResetInserter, Signal

from setun.accelerators.group_scale import TernaryRow


def tile_sink_description(rows: int, lanes: int) -> list[tuple[str, int]]:
    """Payload layout for TernaryTile lockstep R-row weight + group-scale input stream."""
    return [
        ("trits", rows * 2 * lanes),
        ("scales", rows * 16),
    ]


def tile_source_description(acc_bits: int = 48) -> list[tuple[str, int]]:
    """Payload layout for TernaryTile serialized 1-row/cycle output stream."""
    return [
        ("result", acc_bits),
        ("row_idx", 16),
    ]


class TernaryTile(Module):
    """R-row x L-lane streaming ternary GEMV tile (Task 2.4, ADR-015, Task 6.3).

    Broadcasts shared int8 activations from a synchronous BRAM buffer (DP16KD / M10K)
    through registered broadcast FFs into R parallel pipelined TernaryRow engines,
    latches stripe completions into an R-deep shadow buffer, and drains valid rows
    (< num_rows) at 1 row/cycle through a registered single-adder barrel-shift pipeline.
    """

    def __init__(
        self,
        rows: int = 4,
        lanes: int = 64,
        group_size: int = 128,
        act_bits: int = 8,
        acc_bits: int = 48,
        max_k: int = 2048,
        max_batch: int = 8,
    ) -> None:
        if rows < 1:
            raise ValueError(
                f"[setun/accelerators/tile.py:TernaryTile] expected rows >= 1, got {rows}."
            )
        if lanes < 1 or group_size < lanes or group_size % lanes != 0:
            raise ValueError(
                f"[setun/accelerators/tile.py:TernaryTile] group_size ({group_size}) must be a "
                f"positive multiple of lanes ({lanes})."
            )
        if max_k < group_size or max_k % lanes != 0:
            raise ValueError(
                f"[setun/accelerators/tile.py:TernaryTile] max_k ({max_k}) must be >= "
                f"group_size ({group_size}) and divisible by lanes ({lanes})."
            )

        self.rows = rows
        self.lanes = lanes
        self.group_size = group_size
        self.act_bits = act_bits
        self.acc_bits = acc_bits
        self.max_k = max_k
        self.row_trit_bits = 2 * lanes
        self.act_slice_bits = lanes * act_bits
        self.max_batch = max_batch
        self.max_act_slices = max_k // lanes
        act_bram_depth = max(max_batch * self.max_act_slices, 128)
        self.act_bram_depth = act_bram_depth

        self.clear = Signal(name="clear")
        self.shift = Signal(6, name="shift")
        self.num_rows = Signal(16, name="num_rows")
        self.batch_m1 = Signal(4, name="batch_m1")
        self.out_tok_idx = Signal(4, name="out_tok_idx")

        addr_max = max(self.max_act_slices, 2)
        self.act_wr_addr = Signal(max=act_bram_depth, name="act_wr_addr")
        self.act_wr_data = Signal(self.act_slice_bits, name="act_wr_data")
        self.act_wr_en = Signal(name="act_wr_en")

        self.sink = stream.Endpoint(tile_sink_description(rows=rows, lanes=lanes))
        self.source = stream.Endpoint(tile_source_description(acc_bits=acc_bits))

        self.clock_domains.cd_sys = ClockDomain("sys")
        self.ios = {
            self.cd_sys.clk,
            self.cd_sys.rst,
            self.clear,
            self.shift,
            self.num_rows,
            self.batch_m1,
            self.out_tok_idx,
            self.act_wr_addr,
            self.act_wr_data,
            self.act_wr_en,
            self.sink.valid,
            self.sink.ready,
            self.sink.last,
            self.sink.trits,
            self.sink.scales,
            self.source.valid,
            self.source.ready,
            self.source.last,
            self.source.result,
            self.source.row_idx,
        }

        # Synchronous activation BRAM (depth >= 128 guarantees DP16KD / M10K block RAM)
        act_mem = Memory(width=self.act_slice_bits, depth=act_bram_depth)
        act_wr_port = act_mem.get_port(write_capable=True)
        act_rd_port = act_mem.get_port(async_read=False)
        self.specials += act_mem, act_wr_port, act_rd_port

        act_beat_idx = Signal(max=addr_max, name="act_beat_idx")
        in_tok_idx = Signal(4, name="in_tok_idx")
        tok_act_base = Signal(max=act_bram_depth, name="tok_act_base")
        act_rd_addr = Signal(max=act_bram_depth, name="act_rd_addr")
        self.comb += [
            act_rd_addr.eq(tok_act_base + act_beat_idx),
            act_wr_port.adr.eq(self.act_wr_addr),
            act_wr_port.dat_w.eq(self.act_wr_data),
            act_wr_port.we.eq(self.act_wr_en),
            act_rd_port.adr.eq(act_rd_addr),
        ]

        # R parallel pipelined TernaryRow engines (reset cleanly on self.clear)
        row_engines = []
        for r in range(rows):
            eng = ResetInserter()(
                TernaryRow(
                    group_size=group_size,
                    lanes=lanes,
                    act_bits=act_bits,
                    acc_bits=acc_bits,
                    shift=0,
                    pipelined=True,
                )
            )
            setattr(self.submodules, f"row_{r}", eng)
            self.comb += eng.reset.eq(self.clear)
            row_engines.append(eng)

        # 2 BRAM/broadcast stages (s0, s1) + 6 TernaryRow stages = 8-cycle row latency
        self.row_latency = 2 + row_engines[0].latency

        s0_valid = Signal(name="s0_valid")
        s0_last = Signal(name="s0_last")
        s0_trits = Signal(rows * self.row_trit_bits, name="s0_trits", reset_less=True)
        s0_scales = Signal(rows * 16, name="s0_scales", reset_less=True)

        s1_valid = Signal(name="s1_valid")
        s1_last = Signal(name="s1_last")
        s1_acts_rows = [
            Signal(self.act_slice_bits, name=f"s1_acts_r{r}", reset_less=True) for r in range(rows)
        ]
        for _s1_act_sig in s1_acts_rows:
            _s1_act_sig.attr.add("keep")
            _s1_act_sig.attr.add("preserve")
        s1_trits = Signal(rows * self.row_trit_bits, name="s1_trits", reset_less=True)
        s1_scales = Signal(rows * 16, name="s1_scales", reset_less=True)

        # Exact row_latency-stage shift register tracking in-flight stripe completions
        in_stripe_base = Signal(16, name="in_stripe_base")
        commit_v = [Signal(name=f"commit_v_{k}") for k in range(self.row_latency)]
        commit_b = [Signal(16, name=f"commit_b_{k}") for k in range(self.row_latency)]
        commit_t = [Signal(4, name=f"commit_t_{k}") for k in range(self.row_latency)]
        any_commit_inflight = Signal(name="any_commit_inflight")
        commit_base_out = commit_b[self.row_latency - 1]
        commit_tok_out = commit_t[self.row_latency - 1]
        self.comb += any_commit_inflight.eq(reduce(or_, commit_v))

        # R-deep shadow output buffer + 2-stage II=1 output bias/barrel-shift pipeline
        shadow_active = Signal(name="shadow_active")
        shadow_base = Signal(16, name="shadow_base")
        shadow_tok = Signal(4, name="shadow_tok")
        shadow_ptr = Signal(max=max(rows, 2), name="shadow_ptr")
        shadow_limit = Signal(max=rows + 1, name="shadow_limit")
        shadow_regs = Array([Signal((acc_bits, True), name=f"shadow_reg_{r}") for r in range(rows)])
        skid_active = Signal(name="skid_active")
        skid_base = Signal(16, name="skid_base")
        skid_tok = Signal(4, name="skid_tok")
        skid_limit = Signal(max=rows + 1, name="skid_limit")
        skid_regs = [
            Signal((acc_bits, True), name=f"skid_reg_{r}", reset_less=True) for r in range(rows)
        ]
        open_stripes = Signal(3, name="open_stripes")
        open_stripes_next = Signal(3, name="open_stripes_next")
        can_load_shadow = Signal(name="can_load_shadow")
        commit_push = Signal(name="commit_push")
        commit_drop = Signal(name="commit_drop")

        sum_w = acc_bits + 1
        o1_valid = Signal(name="o1_valid")
        o1_biased = Signal((sum_w, True), name="o1_biased")
        o1_shift = Signal(5, name="o1_shift")
        o1_row = Signal(16, name="o1_row")
        o1_tok = Signal(4, name="o1_tok")
        o1_last = Signal(name="o1_last")

        o2_valid = Signal(name="o2_valid")
        o2_result = Signal((acc_bits, True), name="o2_result")
        o2_row = Signal(16, name="o2_row")
        o2_tok = Signal(4, name="o2_tok")
        o2_last = Signal(name="o2_last")

        o2_ready = Signal(name="o2_ready")
        o1_ready = Signal(name="o1_ready")
        shadow_pop = Signal(name="shadow_pop")
        draining_last_shadow = Signal(name="draining_last_shadow")
        can_accept_stripe_end = Signal(name="can_accept_stripe_end")
        accept_stripes = Signal(name="accept_stripes")
        sink_fire = Signal(name="sink_fire")

        rem_commit = Signal(17, name="rem_commit")
        commit_valid_cnt = Signal(max=rows + 1, name="commit_valid_cnt")
        self.comb += [
            If(
                self.num_rows > commit_base_out, rem_commit.eq(self.num_rows - commit_base_out)
            ).Else(rem_commit.eq(0)),
            If(rem_commit >= rows, commit_valid_cnt.eq(rows)).Else(commit_valid_cnt.eq(rem_commit)),
            o2_ready.eq((~o2_valid) | self.source.ready),
            o1_ready.eq((~o1_valid) | o2_ready),
            shadow_pop.eq(shadow_active & o1_ready),
            draining_last_shadow.eq(shadow_pop & ((shadow_ptr + 1) >= shadow_limit)),
            can_load_shadow.eq((~shadow_active) | draining_last_shadow),
            can_accept_stripe_end.eq(
                (open_stripes < 2) if rows > 1 else ((~any_commit_inflight) & can_load_shadow)
            ),
            accept_stripes.eq((self.num_rows != 0) & (in_stripe_base < self.num_rows)),
            If(~accept_stripes, self.sink.ready.eq(0))
            .Elif(self.sink.last, self.sink.ready.eq(can_accept_stripe_end))
            .Else(self.sink.ready.eq(1)),
            sink_fire.eq(self.sink.valid & self.sink.ready),
        ]

        for r, eng in enumerate(row_engines):
            t_lo = r * self.row_trit_bits
            t_hi = (r + 1) * self.row_trit_bits
            s_lo = r * 16
            s_hi = (r + 1) * 16
            self.comb += [
                eng.trits_packed.eq(s1_trits[t_lo:t_hi]),
                eng.acts_packed.eq(s1_acts_rows[r]),
                eng.scale_u16.eq(s1_scales[s_lo:s_hi]),
                eng.in_valid.eq(s1_valid),
                eng.row_last.eq(s1_last),
            ]

        # Output Stage o1 combinational: 1 dynamic rounding-bias LUT + 1 signed 49b adder
        raw_sel = Signal((acc_bits, True), name="raw_sel")
        raw_ext = Signal((sum_w, True), name="raw_ext")
        eff_shift = Signal(5, name="tile_eff_shift")
        bias_val = Signal((sum_w, True), name="tile_bias_val")
        cur_out_row = Signal(16, name="cur_out_row")
        cur_is_last = Signal(name="cur_is_last")

        bias_cases: dict[int | str, object] = {0: bias_val.eq(0)}
        for s in range(1, 31):
            bias_cases[s] = bias_val.eq(Constant(1 << (s - 1), (sum_w, True)))
        bias_cases["default"] = bias_val.eq(Constant(1 << 29, (sum_w, True)))

        self.comb += [
            raw_sel.eq(shadow_regs[shadow_ptr]),
            raw_ext.eq(raw_sel),
            eff_shift.eq(Mux(self.shift >= 30, 30, self.shift[:5])),
            Case(eff_shift, bias_cases),
            cur_out_row.eq(shadow_base + shadow_ptr),
            cur_is_last.eq(
                (self.num_rows != 0)
                & ((cur_out_row + 1) == self.num_rows)
                & (shadow_tok == self.batch_m1)
            ),
        ]

        # Output Stage o2 combinational: 5-stage logarithmic barrel shift (>>16..>>1)
        bs_16 = Signal((sum_w, True), name="bs_16")
        bs_8 = Signal((sum_w, True), name="bs_8")
        bs_4 = Signal((sum_w, True), name="bs_4")
        bs_2 = Signal((sum_w, True), name="bs_2")
        bs_1 = Signal((sum_w, True), name="bs_1")
        self.comb += [
            If(o1_shift[4], bs_16.eq(o1_biased >> 16)).Else(bs_16.eq(o1_biased)),
            If(o1_shift[3], bs_8.eq(bs_16 >> 8)).Else(bs_8.eq(bs_16)),
            If(o1_shift[2], bs_4.eq(bs_8 >> 4)).Else(bs_4.eq(bs_8)),
            If(o1_shift[1], bs_2.eq(bs_4 >> 2)).Else(bs_2.eq(bs_4)),
            If(o1_shift[0], bs_1.eq(bs_2 >> 1)).Else(bs_1.eq(bs_2)),
            self.source.valid.eq(o2_valid),
            self.source.result.eq(o2_result),
            self.source.row_idx.eq(o2_row),
            self.source.last.eq(o2_last),
            self.out_tok_idx.eq(o2_tok),
        ]

        row0_out_valid = row_engines[0].out_valid
        self.comb += [
            commit_push.eq(row0_out_valid & (commit_valid_cnt != 0)),
            commit_drop.eq(row0_out_valid & (commit_valid_cnt == 0)),
            open_stripes_next.eq(
                open_stripes
                + Mux(sink_fire & self.sink.last, 1, 0)
                - Mux(draining_last_shadow, 1, 0)
                - Mux(commit_drop, 1, 0)
            ),
        ]
        latch_shadow_stmts = [shadow_regs[r].eq(row_engines[r].result) for r in range(rows)]
        latch_skid_stmts = [skid_regs[r].eq(row_engines[r].result) for r in range(rows)]
        shift_skid_to_shadow_stmts = [shadow_regs[r].eq(skid_regs[r]) for r in range(rows)]
        commit_shift_stmts = []
        for k in range(1, self.row_latency):
            commit_shift_stmts.extend(
                [
                    commit_v[k].eq(commit_v[k - 1]),
                    commit_b[k].eq(commit_b[k - 1]),
                    commit_t[k].eq(commit_t[k - 1]),
                ]
            )

        self.sync += [
            If(
                self.clear,
                act_beat_idx.eq(0),
                in_tok_idx.eq(0),
                tok_act_base.eq(0),
                in_stripe_base.eq(0),
                s0_valid.eq(0),
                s0_last.eq(0),
                s1_valid.eq(0),
                s1_last.eq(0),
                *[cv.eq(0) for cv in commit_v],
                *[cb.eq(0) for cb in commit_b],
                *[ct.eq(0) for ct in commit_t],
                shadow_active.eq(0),
                skid_active.eq(0),
                skid_base.eq(0),
                skid_tok.eq(0),
                skid_limit.eq(0),
                open_stripes.eq(0),
                shadow_base.eq(0),
                shadow_tok.eq(0),
                shadow_ptr.eq(0),
                shadow_limit.eq(0),
                o1_valid.eq(0),
                o1_tok.eq(0),
                o2_valid.eq(0),
                o2_tok.eq(0),
            ).Else(
                s0_valid.eq(sink_fire),
                If(
                    sink_fire,
                    s0_last.eq(self.sink.last),
                    s0_trits.eq(self.sink.trits),
                    s0_scales.eq(self.sink.scales),
                ),
                s1_valid.eq(s0_valid),
                s1_last.eq(s0_last),
                *[s1_act_r.eq(act_rd_port.dat_r) for s1_act_r in s1_acts_rows],
                s1_trits.eq(s0_trits),
                s1_scales.eq(s0_scales),
                commit_v[0].eq(sink_fire & self.sink.last),
                If(
                    sink_fire & self.sink.last,
                    commit_b[0].eq(in_stripe_base),
                    commit_t[0].eq(in_tok_idx),
                ),
                *commit_shift_stmts,
                If(
                    sink_fire,
                    If(
                        self.sink.last,
                        act_beat_idx.eq(0),
                        If(
                            in_tok_idx < self.batch_m1,
                            in_tok_idx.eq(in_tok_idx + 1),
                            tok_act_base.eq(tok_act_base + act_beat_idx + 1),
                        ).Else(
                            in_tok_idx.eq(0),
                            tok_act_base.eq(0),
                            in_stripe_base.eq(in_stripe_base + rows),
                        ),
                    )
                    .Elif(act_beat_idx == (self.max_act_slices - 1), act_beat_idx.eq(0))
                    .Else(act_beat_idx.eq(act_beat_idx + 1)),
                ),
                If(
                    o2_ready,
                    o2_valid.eq(o1_valid),
                    If(
                        o1_valid,
                        o2_result.eq(bs_1[:acc_bits]),
                        o2_row.eq(o1_row),
                        o2_tok.eq(o1_tok),
                        o2_last.eq(o1_last),
                    ),
                ),
                If(
                    o1_ready,
                    o1_valid.eq(shadow_active),
                    If(
                        shadow_active,
                        o1_biased.eq(raw_ext + bias_val),
                        o1_shift.eq(eff_shift),
                        o1_row.eq(cur_out_row),
                        o1_tok.eq(shadow_tok),
                        o1_last.eq(cur_is_last),
                    ),
                ),
                open_stripes.eq(open_stripes_next),
                *(
                    [
                        If(
                            skid_active,
                            If(
                                draining_last_shadow,
                                *shift_skid_to_shadow_stmts,
                                shadow_base.eq(skid_base),
                                shadow_tok.eq(skid_tok),
                                shadow_ptr.eq(0),
                                shadow_limit.eq(skid_limit),
                                shadow_active.eq(1),
                                skid_active.eq(0),
                            ).Elif(shadow_pop, shadow_ptr.eq(shadow_ptr + 1)),
                        )
                        .Elif(
                            commit_push & can_load_shadow,
                            *latch_shadow_stmts,
                            shadow_base.eq(commit_base_out),
                            shadow_tok.eq(commit_tok_out),
                            shadow_ptr.eq(0),
                            shadow_limit.eq(commit_valid_cnt),
                            shadow_active.eq(1),
                        )
                        .Elif(
                            commit_push & (~can_load_shadow),
                            *latch_skid_stmts,
                            skid_base.eq(commit_base_out),
                            skid_tok.eq(commit_tok_out),
                            skid_limit.eq(commit_valid_cnt),
                            skid_active.eq(1),
                            If(shadow_pop, shadow_ptr.eq(shadow_ptr + 1)),
                        )
                        .Elif(
                            shadow_pop,
                            If(
                                draining_last_shadow,
                                shadow_active.eq(0),
                                shadow_ptr.eq(0),
                            ).Else(shadow_ptr.eq(shadow_ptr + 1)),
                        )
                    ]
                    if rows > 1
                    else [
                        If(
                            commit_push,
                            *latch_shadow_stmts,
                            shadow_base.eq(commit_base_out),
                            shadow_tok.eq(commit_tok_out),
                            shadow_ptr.eq(0),
                            shadow_limit.eq(commit_valid_cnt),
                            shadow_active.eq(1),
                        ).Elif(
                            shadow_pop,
                            If(
                                draining_last_shadow,
                                shadow_active.eq(0),
                                shadow_ptr.eq(0),
                            ).Else(shadow_ptr.eq(shadow_ptr + 1)),
                        )
                    ]
                ),
            )
        ]
