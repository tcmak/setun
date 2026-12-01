# Next Up

- **Current Focus:** Season 4 — Track A (`7.4` End-to-End `M1` Golden Token Parity) & Track D (`AccelDriver` Sessions + `setun bench`)
- **Completed Pre-Board Milestones:**
  - **Season 1 & Season 2 (`COMPLETE — Gate 3 Passed`):** Bit-exact `TernaryTile` + `TernaryAccel` DMA + `M0` 16-token `sim` parity.
  - **Season 3 Pre-Board (`6.1`–`6.4`, `3.3b`):** ECPIX-5 / DE10-Nano targets, `make fpga-build`, SD/DDR `.ttape` image exporter + FNV-1a verifier, and Etherbone/UARTBone board backend (`6.5`, `6.6`, `6.8` awaiting physical board arrival).
  - **Track A Phase 1 (`1.1`–`1.8`, `COMPLETE — Gate 1 Passed`):** `1bitLLM/bitnet_b1_58-large` `.ttape` conversion, golden integer `M1` reference (`+0.39%` PPL delta, `96.60%` top-1 agreement), golden vectors, and `ADR-002` activation study.
  - **Track A `7.1` (`COMPLETE`), `7.2` (`ref`/`sim` VERIFIED) & `7.3` (`sim`/DDR-model VERIFIED):**
    - Published `docs/memory_budget.md` (`172.14 MiB` hybrid DDR arena) and `--ddr-manifest` preload fast path.
    - Verified real `700M` `M1` Layer 0 bit-exact on Verilator RTL (`20/20` ops) and all 24 layers bit-exact via `AccelDriver` (`5,343/5,343` ops).
    - Tuned DMA bursts (`256`/`128` words), added 2-bank activation double-buffering (`ctrl.act_bank`) + zero-DMA shared activation reuse (`ctrl.reuse_acts`), and lifted Verilator `SetunSimSoC` streaming bus utilization from `49.58%` to **`97.65%`** (`88.40%` analytical DDR3 efficiency in `docs/bandwidth_tuning.md`, passing `>= 70%` target).
- **Next Active Tasks (`PLAN.md`):**
  1. **`7.4`:** Verify 5 fixed prompts x 64 greedy tokens (`320/320`) bit-exact via `setun run --tokenizer` against `tests/vectors/ref_tokens.json`.
  2. **`8.1` & `8.3`:** Multi-turn `M1` runtime sessions (`KV` reset/continue, streaming) and `setun bench` harness.
  3. **Silicon Sign-Off (`6.5`, `6.6`, `7.2b`, `7.3b`, `7.4b`, `7.5`, `7.6`):** Queued for physical bring-up once DE10-Nano arrives.
