# Next Up

- **Current Focus:** Season 4 Gate 7 (`v0.1`) Completion — 1-Hour Silicon Soak (`7.5`), Power/Roofline Report (`7.6`, `8.3b`), & `docs/results.md` Showcase (`6.6`, `6.8`)
- **Completed Silicon & Timing Milestones (DE10-Nano `5CSEBA6U23I7`):**
  - **`4096 x 4096` Strict 4-Corner 0-DSP Timing Closure (`104.60 MHz` COMPLETE):** `WNS = +0.440 ns`, `9,580` ALMs (`22.9%`), `81` M10K (`14.6%`), `0` DSPs (`.rbf` `ffef0de9...`).
  - **Gate 6 (`M0` Silicon COMPLETE):** `561/561`-op parity, 256-token DDR3 soak (`303.23 MB/s`), `3,423.0 tok/s` HW decode (`reports/bench_m0_de10nano.{json,md}`).
  - **`M1` `700M` Silicon Parity, Bandwidth & Canonical `320/320` Generation (`7.2b`, `7.3b`, `7.4b` COMPLETE):** `822/822` 24-layer ops bit-exact; `320/320` (`5 x 64`) canonical greedy tokens + UTF-8 CLI streaming bit-exact vs `tests/vectors/ref_tokens.json`; `91.57%` (`366.28 MB/s`) decode bus util; `2.010 tok/s` HW decode / `11.873 tok/s` HW prefill / `ppl=19.5144` (`reports/bench_m1_de10nano.{json,md}`).
- **Remaining Gate 7 (`v0.1`) Checklist:**
  1. **`7.5` Silicon 1-Hour Stability Soak:** Run continuous 60-minute `M1` DDR3 burst soak on DE10-Nano asserting `0` hardware errors and bit-exact token/checksum determinism across every iteration.
  2. **`8.3b` / `6.6` Inline Power Measurement (Optional Meter):** Re-run `setun bench --backend board --power-watts <W>` if a USB/DC wattmeter is attached.
  3. **`7.6` / `6.8` Roofline & Hardware Showcase (`docs/results.md` + `README.md`):** Publish `usable_bandwidth / bytes_per_token` roofline gap analysis, `0-DSP` resource tables, and DE10-Nano bring-up results.
