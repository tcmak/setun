# Next Up

- **Current Focus:** Season 4 — `8.1c` Flat Binary Edge ABI Exporter (`.sched.bin` / `.weights.bin`) & Track E (`4.9` / `8.4` Prefill Batching)
- **Completed Pre-Board Season 4 Milestones:**
  - **Track A (`7.1`, `7.2a`, `7.3a`, `7.3c`, `7.4a` COMPLETE pre-board):**
    - `7.1`: `172.14 MiB` hybrid DDR budget (`fits_ecpix5` & `fits_de10nano`).
    - `7.2a`: Full `700M` `M1` Layer 0 on Verilator RTL + all 24 layers via `AccelDriver` bit-exact.
    - `7.3a` & `7.3c`: `97.65%` SimSoC burst util + `>= 70%` Verilator 20-cycle-DRAM `WishboneBurstToAvalonMM` / `WishboneBurstToLiteDRAM` bridges + `devmem://` transport (`ADR-016`).
    - `7.4a`: `setun run m1.ttape --backend ref --prompt ... --tokenizer tokenizer.json --tokens 64` verified `320/320` greedy tokens & streamed text bit-exact (`45.56M` cycles/step = `~2.2 tok/s` projected at `100 MHz`).
  - **Track D (`8.1a`, `8.1b`, `8.2`, `8.3a` COMPLETE pre-board):**
    - `8.1a` & `8.1b`: Stateful `M1Session`, KV continuation/reset, UTF-8 streaming, precompiled `M1LaunchSchedule` (`--schedule`), and multi-turn `--turn` CLI.
    - `8.3a`: Single-command `setun bench` harness (`ref` & Verilator `sim`) reporting `hw`/`wall` decode & prefill `tok/s`, `TTFT`, `J/tok`, `hw` vs `ref_int`/`ref_fp32` perplexity, and deterministic `config_hash` (`hwconfig + model + git_commit`).
- **Next Active Tasks (`PLAN.md`):**
  1. **`8.1c` (Track D — Edge ABI Handoff):** Flat binary `.sched.bin` + `.weights.bin` + `setun_abi.h` `mmap` exporter for the standalone `veriObjC` edge runner repo.
  2. **Track E (`4.9` / `8.4`):** Batched tile / GEMM mode for prefill (`>= 4x` faster TTFT on 512-token prompt vs token-by-token).
  3. **Silicon Sign-Off (`6.5`, `6.6`, `7.2b`, `7.3b`, `7.4b`, `7.5`, `7.6`, `8.3b`):** Queued for physical bring-up once DE10-Nano arrives.
