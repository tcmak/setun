"""3-stage pipelined output requantization and int8 saturation core (Task 2.5 & Task 6.3)."""

from __future__ import annotations

from litex.soc.interconnect import stream
from migen import Case, Cat, ClockDomain, Constant, If, Module, Mux, Signal

from setun.accelerators.group_scale import _nibble_mul_signed


def requantize_sink_description(in_bits: int = 48) -> list[tuple[str, int]]:
    """Payload layout matching TernaryTile.source for direct stream.Endpoint.connect()."""
    return [
        ("result", in_bits),
        ("row_idx", 16),
    ]


def requantize_source_description(out_bits: int = 8) -> list[tuple[str, int]]:
    """Payload layout for requantized int8 row output stream + saturation telemetry."""
    return [
        ("result", out_bits),
        ("row_idx", 16),
        ("saturated", 1),
    ]


class Requantize(Module):
    """Scale, round-half-up shift (65-bit signed safe), and saturate wide row results to int8.

    Implements a 3-stage interlocked valid/ready pipeline (II = 1, 0 DSPs):
      - Stage 1: 4-bit nibble partial products -> byte halves (lo8, hi8) + bias/ovf LUTs
      - Stage 2: 3:2 carry-save compress + single 65-bit CPA (lo8 + (hi8 << 8) + bias)
      - Stage 3: parallel pre-shift mask saturation + tapered barrel shift to out_bits.
    """

    def __init__(
        self,
        in_bits: int = 48,
        out_bits: int = 8,
    ) -> None:
        if out_bits < 2 or in_bits < out_bits:
            raise ValueError(
                f"[setun/accelerators/requantize.py:Requantize] expected in_bits ({in_bits}) >= "
                f"out_bits ({out_bits}) >= 2."
            )

        self.in_bits = in_bits
        self.out_bits = out_bits
        self.latency = 3
        self.sum_bits = max(in_bits + 17, 65)
        byte_prod_bits = in_bits + 8

        self.clear = Signal(name="clear")
        self.scale_u16 = Signal(16, name="scale_u16")
        self.shift = Signal(6, name="shift")
        self.symmetric = Signal(name="symmetric")

        self.sink = stream.Endpoint(requantize_sink_description(in_bits=in_bits))
        self.source = stream.Endpoint(requantize_source_description(out_bits=out_bits))

        self.clock_domains.cd_sys = ClockDomain("sys")
        self.ios = {
            self.cd_sys.clk,
            self.cd_sys.rst,
            self.clear,
            self.scale_u16,
            self.shift,
            self.symmetric,
            self.sink.valid,
            self.sink.ready,
            self.sink.last,
            self.sink.result,
            self.sink.row_idx,
            self.source.valid,
            self.source.ready,
            self.source.last,
            self.source.result,
            self.source.row_idx,
            self.source.saturated,
        }

        in_signed = Signal((in_bits, True), name="in_signed")
        eff_shift = Signal(6, name="eff_shift")
        self.comb += [
            in_signed.eq(self.sink.result),
            eff_shift.eq(Mux(self.shift == 63, 62, self.shift)),
        ]

        nibs = [
            _nibble_mul_signed(
                self, in_signed, in_bits, self.scale_u16[4 * k : 4 * (k + 1)], f"rq{k}"
            )
            for k in range(4)
        ]
        n0_e = Signal((byte_prod_bits, True), name="rq_n0_e")
        n1_e = Signal((byte_prod_bits, True), name="rq_n1_e")
        n1_s = Signal((byte_prod_bits, True), name="rq_n1_s")
        n2_e = Signal((byte_prod_bits, True), name="rq_n2_e")
        n3_e = Signal((byte_prod_bits, True), name="rq_n3_e")
        n3_s = Signal((byte_prod_bits, True), name="rq_n3_s")
        lo8_comb = Signal((byte_prod_bits, True), name="lo8_comb")
        hi8_comb = Signal((byte_prod_bits, True), name="hi8_comb")
        self.comb += [
            n0_e.eq(nibs[0]),
            n1_e.eq(nibs[1]),
            n1_s.eq(Cat(Constant(0, 4), n1_e[: byte_prod_bits - 4])),
            lo8_comb.eq(n0_e + n1_s),
            n2_e.eq(nibs[2]),
            n3_e.eq(nibs[3]),
            n3_s.eq(Cat(Constant(0, 4), n3_e[: byte_prod_bits - 4])),
            hi8_comb.eq(n2_e + n3_s),
        ]

        full_mask = (1 << self.sum_bits) - 1
        bias_comb = Signal((self.sum_bits, True), name="bias_comb")
        ovf_mask_comb = Signal(self.sum_bits, name="ovf_mask_comb")
        table_cases: dict[int | str, object] = {}
        for s in range(63):
            b_val = 0 if s == 0 else (1 << (s - 1))
            low_bits = s + out_bits - 1
            m_val = 0 if low_bits >= self.sum_bits else (full_mask ^ ((1 << low_bits) - 1))
            table_cases[s] = [
                bias_comb.eq(Constant(b_val, (self.sum_bits, True))),
                ovf_mask_comb.eq(Constant(m_val, self.sum_bits)),
            ]
        table_cases["default"] = table_cases[62]
        self.comb += Case(eff_shift, table_cases)

        s1_valid = Signal(name="s1_valid")
        s1_lo8 = Signal((byte_prod_bits, True), name="s1_lo8")
        s1_hi8 = Signal((byte_prod_bits, True), name="s1_hi8")
        s1_bias = Signal((self.sum_bits, True), name="s1_bias")
        s1_ovf_mask = Signal(self.sum_bits, name="s1_ovf_mask")
        s1_shift = Signal(6, name="s1_shift")
        s1_sym = Signal(name="s1_sym")
        s1_row_idx = Signal(16, name="s1_row_idx")
        s1_last = Signal(name="s1_last")

        s2_valid = Signal(name="s2_valid")
        s2_val = Signal((self.sum_bits, True), name="s2_val")
        s2_ovf_mask = Signal(self.sum_bits, name="s2_ovf_mask")
        s2_shift = Signal(6, name="s2_shift")
        s2_sym = Signal(name="s2_sym")
        s2_row_idx = Signal(16, name="s2_row_idx")
        s2_last = Signal(name="s2_last")

        s3_valid = Signal(name="s3_valid")
        s3_result = Signal((out_bits, True), name="s3_result")
        s3_row_idx = Signal(16, name="s3_row_idx")
        s3_saturated = Signal(name="s3_saturated")
        s3_last = Signal(name="s3_last")

        s3_ready = Signal(name="s3_ready")
        s2_ready = Signal(name="s2_ready")
        s1_ready = Signal(name="s1_ready")
        self.comb += [
            s3_ready.eq((~s3_valid) | self.source.ready),
            s2_ready.eq((~s2_valid) | s3_ready),
            s1_ready.eq((~s1_valid) | s2_ready),
            self.sink.ready.eq(s1_ready),
        ]

        # Stage 2: 3:2 CSA + single 65-bit CPA
        lo8_ext = Signal((self.sum_bits, True), name="lo8_ext")
        hi8_ext = Signal((self.sum_bits, True), name="hi8_ext")
        hi8_sh = Signal((self.sum_bits, True), name="hi8_sh")
        csa_s = Signal((self.sum_bits, True), name="csa_s")
        csa_c_raw = Signal(self.sum_bits, name="csa_c_raw")
        csa_c = Signal((self.sum_bits, True), name="csa_c")
        biased_sum = Signal((self.sum_bits, True), name="biased_sum")

        self.comb += [
            lo8_ext.eq(s1_lo8),
            hi8_ext.eq(s1_hi8),
            hi8_sh.eq(Cat(Constant(0, 8), hi8_ext[: self.sum_bits - 8])),
            csa_s.eq(lo8_ext ^ hi8_sh ^ s1_bias),
            csa_c_raw.eq((lo8_ext & hi8_sh) | (lo8_ext & s1_bias) | (hi8_sh & s1_bias)),
            csa_c.eq(Cat(Constant(0, 1), csa_c_raw[: self.sum_bits - 1])),
            biased_sum.eq(csa_s + csa_c),
        ]

        # Stage 3a: Tapered barrel shift extracting exact low out_bits
        w5 = out_bits + 31
        w4 = out_bits + 15
        w3 = out_bits + 7
        w2 = out_bits + 3
        w1 = out_bits + 1
        sh32_full = Signal((self.sum_bits, True), name="sh32_full")
        sh_32 = Signal(w5, name="sh_32")
        sh_16 = Signal(w4, name="sh_16")
        sh_8 = Signal(w3, name="sh_8")
        sh_4 = Signal(w2, name="sh_4")
        sh_2 = Signal(w1, name="sh_2")
        shifted_low = Signal(out_bits, name="shifted_low")
        self.comb += [
            sh32_full.eq(s2_val >> 32),
            If(s2_shift[5], sh_32.eq(sh32_full[:w5])).Else(sh_32.eq(s2_val[:w5])),
            If(s2_shift[4], sh_16.eq(sh_32[16:w5])).Else(sh_16.eq(sh_32[:w4])),
            If(s2_shift[3], sh_8.eq(sh_16[8:w4])).Else(sh_8.eq(sh_16[:w3])),
            If(s2_shift[2], sh_4.eq(sh_8[4:w3])).Else(sh_4.eq(sh_8[:w2])),
            If(s2_shift[1], sh_2.eq(sh_4[2:w2])).Else(sh_2.eq(sh_4[:w1])),
            If(s2_shift[0], shifted_low.eq(sh_2[1:w1])).Else(shifted_low.eq(sh_2[:out_bits])),
        ]

        # Stage 3b: Parallel pre-shift saturation detector (zero shifter delay on critical path)
        q_max = (1 << (out_bits - 1)) - 1
        q_min_asym_u = 1 << (out_bits - 1)
        q_min_sym_u = ((1 << out_bits) - 1) & (-(1 << (out_bits - 1)) + 1)

        sign_bit = Signal(name="sign_bit")
        mag_bits = Signal(self.sum_bits, name="mag_bits")
        mag_exceeds = Signal(name="mag_exceeds")
        neg_sym_tie = Signal(name="neg_sym_tie")
        underflow = Signal(name="underflow")
        overflow = Signal(name="overflow")
        min_out = Signal(out_bits, name="min_out")
        clamped_comb = Signal((out_bits, True), name="clamped_comb")
        sat_comb = Signal(name="sat_comb")

        self.comb += [
            sign_bit.eq(s2_val[self.sum_bits - 1]),
            mag_bits.eq(Mux(sign_bit, ~s2_val, s2_val)),
            mag_exceeds.eq((mag_bits & s2_ovf_mask) != 0),
            overflow.eq((~sign_bit) & mag_exceeds),
            neg_sym_tie.eq(sign_bit & s2_sym & (~mag_exceeds) & (shifted_low == q_min_asym_u)),
            underflow.eq((sign_bit & mag_exceeds) | neg_sym_tie),
            sat_comb.eq(underflow | overflow),
            min_out.eq(Mux(s2_sym, q_min_sym_u, q_min_asym_u)),
            If(underflow, clamped_comb.eq(min_out))
            .Elif(overflow, clamped_comb.eq(q_max))
            .Else(clamped_comb.eq(shifted_low)),
            self.source.valid.eq(s3_valid),
            self.source.result.eq(s3_result),
            self.source.row_idx.eq(s3_row_idx),
            self.source.saturated.eq(s3_saturated),
            self.source.last.eq(s3_last),
        ]

        self.sync += [
            If(
                self.clear,
                s1_valid.eq(0),
                s1_lo8.eq(0),
                s1_hi8.eq(0),
                s1_bias.eq(0),
                s1_ovf_mask.eq(0),
                s1_shift.eq(0),
                s1_sym.eq(0),
                s1_row_idx.eq(0),
                s1_last.eq(0),
                s2_valid.eq(0),
                s2_val.eq(0),
                s2_ovf_mask.eq(0),
                s2_shift.eq(0),
                s2_sym.eq(0),
                s2_row_idx.eq(0),
                s2_last.eq(0),
                s3_valid.eq(0),
                s3_result.eq(0),
                s3_row_idx.eq(0),
                s3_saturated.eq(0),
                s3_last.eq(0),
            ).Else(
                If(
                    s3_ready,
                    s3_valid.eq(s2_valid),
                    If(
                        s2_valid,
                        s3_result.eq(clamped_comb),
                        s3_row_idx.eq(s2_row_idx),
                        s3_saturated.eq(sat_comb),
                        s3_last.eq(s2_last),
                    ),
                ),
                If(
                    s2_ready,
                    s2_valid.eq(s1_valid),
                    If(
                        s1_valid,
                        s2_val.eq(biased_sum),
                        s2_ovf_mask.eq(s1_ovf_mask),
                        s2_shift.eq(s1_shift),
                        s2_sym.eq(s1_sym),
                        s2_row_idx.eq(s1_row_idx),
                        s2_last.eq(s1_last),
                    ),
                ),
                If(
                    s1_ready,
                    s1_valid.eq(self.sink.valid),
                    If(
                        self.sink.valid,
                        s1_lo8.eq(lo8_comb),
                        s1_hi8.eq(hi8_comb),
                        s1_bias.eq(bias_comb),
                        s1_ovf_mask.eq(ovf_mask_comb),
                        s1_shift.eq(eff_shift),
                        s1_sym.eq(self.symmetric),
                        s1_row_idx.eq(self.sink.row_idx),
                        s1_last.eq(self.sink.last),
                    ),
                ),
            )
        ]
