# Next Up

- **Current Focus:** Season 4 — Track A (`7.4` End-to-End `M1` Golden Token Parity) & Track D (`AccelDriver` Sessions + `setun bench`)
- **Completed Pre-Board Architecture & Milestones:**
  - **4-Layer Hardware Portability (`7.3c` / `ADR-016`, COMPLETE):**
    - `setun/soc/bridges.py`: Pipelined `WishboneBurstToAvalonMM` (`targets/de10nano.py`), pipelined `WishboneBurstToLiteDRAM` (`targets/ecpix5.py`), and `attach_ternary_accel()` verified `>= 70%` bus utilization under 20-cycle DRAM latency + random stalls in Verilator (`tests/unit/test_dram_bridges_7_3c.py`).
    - `setun/runtime/devmem.py`: Generic zero-copy Linux `/dev/mem` `mmap` transport (`devmem://`) parameterized strictly by URI + `csr.json` for SoC FPGAs (DE10-Nano Cortex-A9 `lwhps2fpga` + `mem=512M` split).
  - **Track A `7.1`, `7.2a`, `7.3a`, `7.3c` (`COMPLETE` pre-board):** `172.14 MiB` hybrid DDR budget, bit-exact `700M` `M1` Layer 0 on RTL + 24 layers via `AccelDriver`, `97.65%` SimSoC burst util, and `>= 70%` 20-cycle-DRAM bridge util.
- **Next Active Tasks (`PLAN.md`):**
  1. **`7.4`:** Verify 5 fixed prompts x 64 greedy tokens (`320/320`) bit-exact via `setun run --tokenizer` against `tests/vectors/ref_tokens.json`.
  2. **`8.1` & `8.3`:** Multi-turn `M1` runtime sessions (`KV` reset/continue, streaming) and `setun bench` harness.
  3. **Silicon Sign-Off (`6.5`, `6.6`, `7.2b`, `7.3b`, `7.4b`, `7.5`, `7.6`):** Queued for physical bring-up once DE10-Nano arrives.
