# Next Up

- **Current Focus:** Season 4 — Track D (`8.1` Multi-Turn `M1` Sessions & `8.3` `setun bench` Harness)
- **Completed Pre-Board Season 4 Milestones:**
  - **Track A (`7.1`, `7.2a`, `7.3a`, `7.3c`, `7.4a` COMPLETE pre-board):**
    - `7.1`: `172.14 MiB` hybrid DDR budget (`fits_ecpix5` & `fits_de10nano`).
    - `7.2a`: Full `700M` `M1` Layer 0 on Verilator RTL + all 24 layers via `AccelDriver` bit-exact.
    - `7.3a` & `7.3c`: `97.65%` SimSoC burst util + `>= 70%` Verilator 20-cycle-DRAM `WishboneBurstToAvalonMM` / `WishboneBurstToLiteDRAM` bridges + `devmem://` transport (`ADR-016`).
    - `7.4a`: `setun run m1.ttape --backend ref --prompt ... --tokenizer tokenizer.json --tokens 64` verified **`320/320` greedy tokens & streamed text bit-exact** across all 5 canonical prompts (`67,200` GEMV launches, `45.56M` cycles/step = `~2.2 tok/s` projected at `100 MHz`).
- **Next Active Software/Sim Tasks (`PLAN.md`):**
  1. **`8.1`:** `M1` multi-turn session API (`KV` cache continuation & reset, token streaming, deterministic error handling).
  2. **`8.3`:** Reproducible `setun bench` harness emitting JSON + Markdown throughput/power/utilization tables (`reports/`).
  3. **Silicon Sign-Off (`6.5`, `6.6`, `7.2b`, `7.3b`, `7.4b`, `7.5`, `7.6`, `8.2`):** Queued for physical bring-up once DE10-Nano arrives.
