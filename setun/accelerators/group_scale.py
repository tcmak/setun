"""Group accumulate, scale multiply, and cross-group row accumulator (Task 2.2 & Task 6.3)."""

from __future__ import annotations

from migen import Cat, Constant, If, Module, Mux, Signal

from setun.accelerators.ternary_dot import TernaryDot
from setun.ref.ops import dot_bit_width, group_sum_bit_width


def _nibble_mul_signed(m: Module, x_sig: Signal, x_bits: int, u4: Signal, pfx: str) -> Signal:
    """Compute signed x_sig * unsigned 4-bit u4 in 2 adder levels with 0 DSPs."""
    out_w = x_bits + 4
    x_ext = Signal((out_w, True), name=f"{pfx}_ext")
    m.comb += x_ext.eq(x_sig)
    terms: list[Signal] = []
    for b in range(4):
        sh = x_ext if b == 0 else Cat(Constant(0, b), x_ext[: out_w - b])
        t = Signal((out_w, True), name=f"{pfx}_t{b}")
        m.comb += t.eq(Mux(u4[b], sh, 0))
        terms.append(t)
    s01 = Signal((out_w, True), name=f"{pfx}_s01")
    s23 = Signal((out_w, True), name=f"{pfx}_s23")
    out = Signal((out_w, True), name=f"{pfx}_out")
    m.comb += [s01.eq(terms[0] + terms[1]), s23.eq(terms[2] + terms[3]), out.eq(s01 + s23)]
    return out


class GroupAccumulateScale(Module):
    """Accumulate G/L dot-product beats into a group sum, multiply by scale_u16,
    and accumulate across groups into a wide fixed-point row accumulator.
    """

    def __init__(
        self,
        group_size: int = 128,
        lanes: int = 64,
        act_bits: int = 8,
        acc_bits: int = 48,
        shift: int = 0,
        pipelined: bool = False,
    ) -> None:
        if group_size < lanes or group_size % lanes != 0:
            raise ValueError(
                f"group_size ({group_size}) must be a positive multiple of lanes ({lanes})."
            )
        if shift < 0:
            raise ValueError(f"shift must be >= 0, got {shift}.")

        self.group_size = group_size
        self.lanes = lanes
        self.act_bits = act_bits
        self.acc_bits = acc_bits
        self.shift = shift
        self.pipelined = pipelined
        self.latency = 4 if pipelined else 1
        self.beats_per_group = group_size // lanes

        self.dot_bits = dot_bit_width(lanes, act_bits=act_bits)
        self.group_bits = group_sum_bit_width(group_size, act_bits=act_bits)
        self.prod_bits = self.group_bits + 17

        self.dot_in = Signal((self.dot_bits, True), name="dot_in")
        self.scale_u16 = Signal(16, name="scale_u16")
        self.in_valid = Signal(name="in_valid")
        self.row_last = Signal(name="row_last")
        self.result = Signal((acc_bits, True), name="result")
        self.out_valid = Signal(name="out_valid")

        self.ios = {
            self.dot_in,
            self.scale_u16,
            self.in_valid,
            self.row_last,
            self.result,
            self.out_valid,
        }

        beat_max = max(self.beats_per_group, 2)
        beat_idx = Signal(max=beat_max, name="beat_idx")
        group_acc = Signal((self.group_bits, True), name="group_acc")
        row_acc = Signal((acc_bits, True), name="row_acc")

        cur_group_sum = Signal((self.group_bits, True), name="cur_group_sum")
        is_last_beat = Signal(name="is_last_beat")

        if self.beats_per_group == 1:
            self.comb += [cur_group_sum.eq(self.dot_in), is_last_beat.eq(1)]
        else:
            self.comb += [
                If(beat_idx == 0, cur_group_sum.eq(self.dot_in)).Else(
                    cur_group_sum.eq(group_acc + self.dot_in)
                ),
                is_last_beat.eq((beat_idx == (self.beats_per_group - 1)) | self.row_last),
            ]

        if not pipelined:
            scale_signed = Signal((17, True), name="scale_signed")
            scaled_group = Signal((self.prod_bits, True), name="scaled_group")
            next_row_acc = Signal((acc_bits, True), name="next_row_acc")
            shifted_out = Signal((acc_bits, True), name="shifted_out")

            self.comb += [
                scale_signed.eq(self.scale_u16),
                scaled_group.eq(cur_group_sum * scale_signed),
                next_row_acc.eq(row_acc + scaled_group),
            ]
            if shift == 0:
                self.comb += shifted_out.eq(next_row_acc)
            else:
                self.comb += shifted_out.eq((next_row_acc + (1 << (shift - 1))) >> shift)

            self.sync += [
                self.out_valid.eq(0),
                If(
                    self.in_valid,
                    If(
                        is_last_beat,
                        beat_idx.eq(0),
                        group_acc.eq(0),
                        If(
                            self.row_last,
                            self.result.eq(shifted_out),
                            self.out_valid.eq(1),
                            row_acc.eq(0),
                        ).Else(row_acc.eq(next_row_acc)),
                    ).Else(beat_idx.eq(beat_idx + 1), group_acc.eq(cur_group_sum)),
                ),
            ]
            return

        # 4-stage II=1 pipeline for >= 100 MHz timing closure (Task 6.3)
        g1_valid = Signal(name="g1_valid")
        g1_last = Signal(name="g1_last")
        g1_sum = Signal((self.group_bits, True), name="g1_sum", reset_less=True)
        g1_scale = Signal(16, name="g1_scale", reset_less=True)

        nib_w = self.group_bits + 4
        n_comb = [
            _nibble_mul_signed(
                self, g1_sum, self.group_bits, g1_scale[4 * k : 4 * (k + 1)], f"n{k}"
            )
            for k in range(4)
        ]
        g2_valid = Signal(name="g2_valid")
        g2_last = Signal(name="g2_last")
        g2_nibs = [Signal((nib_w, True), name=f"g2_n{k}", reset_less=True) for k in range(4)]

        sh_nibs: list[Signal] = []
        for k in range(4):
            ext = Signal((self.prod_bits, True), name=f"g2_ext{k}")
            sh_sig = Signal((self.prod_bits, True), name=f"g2_sh{k}")
            sh_amt = 4 * k
            self.comb += [
                ext.eq(g2_nibs[k]),
                sh_sig.eq(
                    ext if sh_amt == 0 else Cat(Constant(0, sh_amt), ext[: self.prod_bits - sh_amt])
                ),
            ]
            sh_nibs.append(sh_sig)

        p01 = Signal((self.prod_bits, True), name="g2_p01")
        p23 = Signal((self.prod_bits, True), name="g2_p23")
        g3_valid = Signal(name="g3_valid")
        g3_last = Signal(name="g3_last")
        g3_scaled = Signal((self.prod_bits, True), name="g3_scaled", reset_less=True)
        self.comb += [p01.eq(sh_nibs[0] + sh_nibs[1]), p23.eq(sh_nibs[2] + sh_nibs[3])]

        next_row_acc = Signal((acc_bits, True), name="next_row_acc")
        shifted_out = Signal((acc_bits, True), name="shifted_out")
        self.comb += next_row_acc.eq(row_acc + g3_scaled)
        if shift == 0:
            self.comb += shifted_out.eq(next_row_acc)
        else:
            self.comb += shifted_out.eq((next_row_acc + (1 << (shift - 1))) >> shift)

        self.sync += [
            g1_valid.eq(0),
            If(
                self.in_valid,
                If(
                    is_last_beat,
                    beat_idx.eq(0),
                    group_acc.eq(0),
                    g1_valid.eq(1),
                    g1_last.eq(self.row_last),
                    g1_sum.eq(cur_group_sum),
                    g1_scale.eq(self.scale_u16),
                ).Else(beat_idx.eq(beat_idx + 1), group_acc.eq(cur_group_sum)),
            ),
            g2_valid.eq(g1_valid),
            g2_last.eq(g1_last),
            *[g2_nibs[k].eq(n_comb[k]) for k in range(4)],
            g3_valid.eq(g2_valid),
            g3_last.eq(g2_last),
            g3_scaled.eq(p01 + p23),
            self.out_valid.eq(0),
            If(
                g3_valid,
                If(
                    g3_last,
                    self.result.eq(shifted_out),
                    self.out_valid.eq(1),
                    row_acc.eq(0),
                ).Else(row_acc.eq(next_row_acc)),
            ),
        ]


class TernaryRow(Module):
    """Single-row streaming ternary dot + group accumulate + scale unit (2.1 + 2.2)."""

    def __init__(
        self,
        group_size: int = 128,
        lanes: int = 64,
        act_bits: int = 8,
        acc_bits: int = 48,
        shift: int = 0,
        pipelined: bool = False,
    ) -> None:
        self.group_size = group_size
        self.lanes = lanes
        self.act_bits = act_bits
        self.pipelined = pipelined

        dot_depth = 3 if pipelined else 0
        self.submodules.dot = TernaryDot(lanes=lanes, act_bits=act_bits, pipeline_depth=dot_depth)
        self.submodules.acc = GroupAccumulateScale(
            group_size=group_size,
            lanes=lanes,
            act_bits=act_bits,
            acc_bits=acc_bits,
            shift=shift,
            pipelined=pipelined,
        )
        self.latency = self.dot.latency + self.acc.latency

        self.trits_packed = self.dot.trits_packed
        self.acts_packed = self.dot.acts_packed
        self.scale_u16 = Signal(16, name="row_scale_u16") if pipelined else self.acc.scale_u16
        self.in_valid = Signal(name="row_in_valid") if pipelined else self.acc.in_valid
        self.row_last = Signal(name="row_last_in") if pipelined else self.acc.row_last
        self.result = self.acc.result
        self.out_valid = self.acc.out_valid

        if not pipelined:
            self.comb += [
                self.dot.in_valid.eq(self.in_valid),
                self.acc.dot_in.eq(self.dot.result),
            ]
        else:
            d1_scale = Signal(16, name="d1_scale", reset_less=True)
            d2_scale = Signal(16, name="d2_scale", reset_less=True)
            d3_scale = Signal(16, name="d3_scale", reset_less=True)
            d1_last = Signal(name="d1_last")
            d2_last = Signal(name="d2_last")
            d3_last = Signal(name="d3_last")
            self.comb += [
                self.dot.in_valid.eq(self.in_valid),
                self.acc.dot_in.eq(self.dot.result),
                self.acc.in_valid.eq(self.dot.out_valid),
                self.acc.scale_u16.eq(d3_scale),
                self.acc.row_last.eq(d3_last),
            ]
            self.sync += [
                d1_scale.eq(self.scale_u16),
                d2_scale.eq(d1_scale),
                d3_scale.eq(d2_scale),
                d1_last.eq(self.row_last),
                d2_last.eq(d1_last),
                d3_last.eq(d2_last),
            ]

        self.ios = {
            self.trits_packed,
            self.acts_packed,
            self.scale_u16,
            self.in_valid,
            self.row_last,
            self.result,
            self.out_valid,
        }
