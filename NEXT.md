# Next Up

- **Current Focus:** Season 4 `M1` (`700M`) Untethered `/dev/mem` Execution & Silicon Completion (`7.4b`, `7.5`, `7.6`, `8.3b`, `6.8`)
- **Completed Silicon & Timing Milestones (DE10-Nano `5CSEBA6U23I7`):**
  - **`4096 x 4096` Strict 4-Corner 0-DSP Timing Closure (`104.60 MHz` COMPLETE):** Registered `reserved_words` + 2-entry Avalon-MM command skid slice in `WishboneBurstToAvalonMM` closed worst-case `-40C..+100C` Quartus STA at **`104.60 MHz`** (`WNS = +0.440 ns`, `9,580` ALMs, `81` M10K, `0` DSPs, `.rbf` SHA-256 `ffef0de9...`).
  - **Gate 6 (`M0` Silicon COMPLETE):** `561/561`-op bit-exact parity, 256-token DDR3 soak (`75.81%` util, `303.23 MB/s`), `reports/bench_m0_de10nano.{json,md}` (`3,423.0 tok/s` HW decode).
  - **`M1` `700M` Silicon Parity & Bandwidth (`7.2b`, `7.3b` COMPLETE):** `172.12 MiB` DDR3 arena loaded & FNV-1a-64 verified (`0xb7a9b7e587a28f1a`); `822/822` 24-layer ops bit-exact; `92.67%` (`370.67 MB/s`) bus util; `2.034 tok/s` HW decode / `11.919 tok/s` HW prefill / `ppl=19.5144` (`reports/bench_m1_de10nano.{json,md}`).
- **Immediate Next Checklist:**
  1. Flash the timing-closed `104.60 MHz` `4096 x 4096` `.rbf` to DE10-Nano, re-verify 24-layer `822/822` parity, and re-stamp `reports/bench_m1_de10nano.{json,md}` on a clean git tree.
  2. Run untethered on-board `/dev/mem` execution on Cortex-A9 (`~2 tok/s` wall-clock) and complete `7.4b` (`5` canonical prompts x `64` greedy tokens = `320/320` bit-exact).
  3. Run `7.5` 1-hour silicon soak, `8.3b` benchmark with measured `--power-watts`, and write `docs/results.md` (`6.6`, `7.6`, `6.8`).
