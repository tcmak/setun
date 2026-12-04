# Next Up

- **Current Focus:** Season 4 — `8.1c` Flat Binary Edge ABI Exporter (`.sched.bin` / `.weights.bin` / `setun_abi.h`)
- **Completed Pre-Board Season 4 Milestones:**
  - **Track A (`7.1`, `7.2a`, `7.3a`, `7.3c`, `7.4a` COMPLETE pre-board)**
  - **Track D (`8.1a`, `8.1b`, `8.2`, `8.3a` COMPLETE pre-board)**
  - **Track E (`4.9`, `8.4` COMPLETE):**
    - `4.9`: 64-token batched prefill (`M0` & `M1`, `ref` & Verilator `sim`) leaves KV cache & final hidden state `0`-ULP bit-exact vs golden.
    - `8.4`: On-chip `R`-bank stripe-replay GEMM (`cfg.batch_m1`, `B = 1..16`) achieves `>= 4x` faster 512-token TTFT (`~7x-11x` on `L=64`) with `0` extra ECP5 `DP16KD`s (`Fmax = 52.69 MHz`).
- **Next Active Tasks (`PLAN.md`):**
  1. **`8.1c` (Track D — Edge ABI Handoff):** Flat binary `.sched.bin` + `.weights.bin` + `setun_abi.h` `mmap` exporter for the standalone `veriObjC` edge runner repo (`setun-edgeRunner`).
  2. **Silicon Sign-Off (`6.5`, `6.6`, `7.2b`, `7.3b`, `7.4b`, `7.5`, `7.6`, `8.3b`):** Queued for physical bring-up once DE10-Nano arrives.
