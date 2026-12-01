# Next Up

- **Current Focus:** Season 4 — Track D (`8.3a` `setun bench` Reproducibility Harness)
- **Completed Pre-Board Season 4 Milestones:**
  - **Track A (`7.1`, `7.2a`, `7.3a`, `7.3c`, `7.4a` COMPLETE pre-board):**
    - `7.1`: `172.14 MiB` hybrid DDR budget (`fits_ecpix5` & `fits_de10nano`).
    - `7.2a`: Full `700M` `M1` Layer 0 on Verilator RTL + all 24 layers via `AccelDriver` bit-exact.
    - `7.3a` & `7.3c`: `97.65%` SimSoC burst util + `>= 70%` Verilator 20-cycle-DRAM `WishboneBurstToAvalonMM` / `WishboneBurstToLiteDRAM` bridges + `devmem://` transport (`ADR-016`).
    - `7.4a`: `setun run m1.ttape --backend ref --prompt ... --tokenizer tokenizer.json --tokens 64` verified `320/320` greedy tokens & streamed text bit-exact (`45.56M` cycles/step = `~2.2 tok/s` projected at `100 MHz`).
- **Next Active Software/Sim Tasks (`PLAN.md` — Track D):**
  1. **`8.1a` (COMPLETE):** Stateful `M1Session` (`open_m1_session`), KV `reset(keep_prefix)` / `continue_turn()`, token & UTF-8 text streaming, and `argmax_sample` verified bit-exact vs single-pass golden history (`ref` & `sim`).
  2. **`8.1b` (COMPLETE):** Precompiled DDR launch schedule (`M1LaunchSchedule`, `setun run --schedule`) & multi-turn `--turn` CLI support.
  3. **`8.3a`:** Reproducible `setun bench` harness (`ref` & `sim`) with decode/prefill `tok/s`, TTFT, optional `J/tok`, reference perplexity, and deterministic `config_hash` (`hwconfig + model + commit`).
  4. **Silicon Sign-Off (`6.5`, `6.6`, `7.2b`, `7.3b`, `7.4b`, `7.5`, `7.6`, `8.3b`):** Queued for physical bring-up once DE10-Nano arrives.
