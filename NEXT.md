# Next Up

- **Current Focus:** Season 4 `M1` (`700M`) Silicon Completion (`7.4b`, `7.5`, `7.6`, `8.3b`, `6.8`) & `4096 x 4096` `>= 100 MHz` STA Re-Closure
- **Completed Silicon Milestones (DE10-Nano `5CSEBA6U23I7`):**
  - **Gate 6 (`M0` Silicon COMPLETE):** `561/561`-op bit-exact parity, 256-token DDR3 soak (`75.81%` util, `303.23 MB/s`), `reports/bench_m0_de10nano.{json,md}` (`3,423.0 tok/s` HW decode).
  - **`M1` `700M` Silicon Parity & Bandwidth (`7.2b`, `7.3b` COMPLETE):** `172.12 MiB` DDR3 arena loaded & FNV-1a-64 verified (`0xb7a9b7e587a28f1a`) via `setun_de10_bridge --load-ddr`; `4096 x 4096` bitstream (`9,360` ALMs, `81` M10K, `0` DSPs); `822/822` 24-layer ops bit-exact; `92.67%` (`370.67 MB/s`) bus util; `2.034 tok/s` HW decode / `11.919 tok/s` HW prefill / `ppl=19.5144` (`reports/bench_m1_de10nano.{json,md}`).
- **Immediate Next Checklist:**
  1. Re-close worst-case 4-corner Quartus STA `>= 100.00 MHz` (`WNS >= 0`) at `max_k=4096, max_rows=4096` (currently `93.68 MHz` / `WNS = -0.675 ns`).
  2. Run `7.4b` (`5` canonical prompts x `64` greedy tokens = `320/320` bit-exact on DE10-Nano — best run via on-board `/dev/mem` or C99/Python local runner on Cortex-A9 to avoid 320 x Ethernet RTT).
  3. Run `7.5` 1-hour silicon soak, `8.3b` benchmark with measured `--power-watts`, and write `docs/results.md` (`6.6`, `7.6`, `6.8`).
