# Next Up

- **Current Focus:** Season 4 — Track A (`M1` `1bitLLM/bitnet_b1_58-large` on DDR Board) & Track D (`AccelDriver` Sessions + `setun bench`)
- **Completed Pre-Board Milestones:**
  - **Season 1 & Season 2 (`COMPLETE — Gate 3 Passed`):** Bit-exact `TernaryTile` + `TernaryAccel` DMA + `M0` 16-token `sim` parity.
  - **Season 3 Pre-Board (`6.1`–`6.4`, `3.3b`):** ECPIX-5 / DE10-Nano targets, `make fpga-build`, SD/DDR `.ttape` image exporter + FNV-1a verifier, and Etherbone/UARTBone board backend (`6.5`, `6.6`, `6.8` awaiting physical board arrival).
  - **Track A Phase 1 (`1.1`–`1.8`, `COMPLETE — Gate 1 Passed`):** `1bitLLM/bitnet_b1_58-large` `.ttape` conversion, golden integer `M1` reference (`+0.39%` PPL delta, `96.60%` top-1 agreement), golden vectors, and `ADR-002` activation study.
  - **Track A `7.1` (`COMPLETE`) & `7.2` (`ref`/`sim` VERIFIED):**
    - Published `docs/memory_budget.md` (`172.14 MiB` hybrid DDR arena = `33.62%` of `512 MiB` ECPIX-5 / `16.81%` of `1024 MiB` DE10-Nano) and wired `--ddr-manifest` preload fast path.
    - Verified real `700M` `M1` Layer 0 bit-exact on Verilator RTL (`20/20` traced ops, `1,899,264` Wishbone beats) and all 24 layers bit-exact via `AccelDriver` vs. `1.5b` golden (`5,343/5,343` traced ops).
- **Next Active Tasks (`PLAN.md`):**
  1. **`7.3`:** Memory-system tuning (`bus_bursting`, burst size / FIFO watermarks, burst output writes, activation reuse/double-buffering) to lift streaming bus utilization from `49.58%` to >= `70%`.
  2. **`7.4`:** Verify 5 fixed prompts x 64 greedy tokens (`320/320`) bit-exact via `setun run --tokenizer` against golden baseline.
  3. **`8.1` & `8.3`:** Multi-turn `M1` runtime sessions (`KV` reset/continue, streaming) and `setun bench` harness.
  4. **Silicon Sign-Off (`6.5`, `6.6`, `7.2` board, `7.5`, `7.6`):** Execute on physical FPGA once hardware arrives.
