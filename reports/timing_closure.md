# Task 6.3 & ADR-017 — Dual-Target FPGA Fit, Sync-BRAM Inference & >= 100 MHz Timing Closure

## 1. Terasic DE10-Nano Full-SoC 4-Corner TimeQuest STA Summary (`SetunDE10NanoSoC`, `R=4, L=64, max_k=4096, max_rows=4096`)

- **Target Device:** Intel Cyclone V SE `5CSEBA6U23I7` (`-I7` Industrial `-40C..+100C`, `seed=1`, `sys_clk = 100.0 MHz`, `nodsp = true`)
- **Achieved `sys_clk` (`divclk`) Fmax:** **`104.60 MHz`** (`sys_wns_ns = +0.440 ns` at worst `-40C` industrial corner; zero negative slack across all 4 `Slow/Fast 1100mV` `-40C/+100C` corners)
- **Logic & Register Utilization:** **`9,580 / 41,910 ALMs`** (`22.9%`), **`11,364 FFs`**
- **Synchronous BRAM Utilization:** **`81 / 553 M10K`** (`14.6%`, `0` MLAB / async LUTRAM)
- **DSP Utilization:** **`0 / 112`** (`nodsp = true`)
- **Bitstream Artifacts (`seed=1`, `4096 x 4096` M1 scratchpads):**
  - `.sof` SHA-256: `dd8df0bab653df390080cfaac75e81ac7c01d9d8380ac6b8222c14493169135e`
  - `.rbf` SHA-256: `ffef0de99207179e9c080122b2201c238d7721d58f8c58b96c726bdf1cb27dac`

## 2. LambdaConcept ECPIX-5 Full-SoC Place-and-Route Summary (`SetunECPIX5SoC`, `R=4, L=64`)

- **Target Device:** Lattice ECP5-5G `LFE5UM5G-85F-8BG554C` (`-nodsp`, `seed=1`, `sys_clk = 100.0 MHz`)
- **Achieved `sys_clk` Fmax:** **`105.53 MHz`** (`sys_wns_ns = +0.524 ns`, zero negative slack across all clocks)
- **Achieved `crg_clkout1` (`init`, 25 MHz) Fmax:** **`365.50 MHz`** (`wns_ns = +37.264 ns`)
- **Logic & Register Utilization:** **`30,743 / 83,640 LUT4`** (`36.8%`), **`12,621 / 83,640 TRELLIS_FF`** (`15.1%`)
- **Synchronous BRAM Utilization:** **`48 / 208 DP16KD`** (`23.1%`, `0` async `TRELLIS_DPR16X4` LUTRAM)
- **DSP Utilization:** **`0 / 156 MULT18X18D`** (`nodsp = true`)
- **Reproducible Bitstream SHA-256 (`seed=1`):** `c67456ba5bb2d078f18a62c4c235e1b02b8b7d0f9653d342df005ebbe890a50c`

## 3. Critical-Path Closure Progression (`33.46 MHz` -> `104.60 MHz` DE10-Nano `4096x4096` / `105.53 MHz` ECPIX-5)

1. **Synchronous `DP16KD` / `M10K` BRAM Inference (`0` Async LUTRAM, `-20k LUT4`):**
   Replaced asynchronous LUTRAM activation reads in `TernaryTile` with synchronous BRAM ports and inferred `DP16KD`/`M10K` FIFOs and stripe-replay memories (`48 DP16KD` on ECPIX-5, `54 M10K` on DE10-Nano).
2. **Pipelined 0-DSP Shift-Add Multipliers & `2 + 2 + 2` `TernaryDot` Split (`ADR-017`):**
   Split `GroupAccumulateScale` and `Requantize` into 4-bit nibble shift-add stages (`0` DSPs) and extended `TernaryDot(L=64)` to `pipeline_depth=3` (`lvl = 1` and `lvl = 3` internal registers), limiting every stage to at most 2 ripple-carry adders.
3. **Per-Row Activation Broadcast & 2-Slot Ping-Pong Commit Buffer (`TernaryTile`):**
   Replicated per-row `keep`/`preserve` 512-bit `s1_acts_r0..r3` registers (eliminating cross-quadrant fanout skew), marked streaming payload registers `reset_less=True`, and added a 2-slot ping-pong `shadow_regs`/`skid_regs` buffer (`open_stripes < 2`) cutting small-`K` batched prefill cycles by ~42% while severing `source.ready -> sink.ready`.
4. **Carry-Free DMA Launch & 2-Entry FIFO Output Register Slices (`TernaryAccel`):**
   Added `_DMA_ACT_PREP`, collapsed `batch_load_words`/`batch_total_slices` into a 2-level narrow `batch_total_groups` product, registered `b_out_pending_r`/`b_out_cur_rows_r`, and decoupled `scale_fifo`/`trit_fifo` BRAM `CE` pins from `WeightUnpacker` backpressure via 2-entry `_StreamSkidSlice` slices.
5. **Pipelined DRAM Burst Bridges (`WishboneBurstToAvalonMM` & `WishboneBurstToLiteDRAM`):**
   Replaced combinational FIFO+inflight carry chains in both `WishboneBurstToLiteDRAM` (`reserved_slots` + 2-entry `port.cmd` register slice) and `WishboneBurstToAvalonMM` (`reserved_words` + 2-entry Avalon-MM command skid slice driving Cyclone V's fixed `f2sdram` hard macro directly from flip-flops, lifting `4096 x 4096` M1-config worst-case `-40C` `Fmax` from `93.68 MHz` / `-0.675 ns` to `104.60 MHz` / `+0.440 ns`).
