# Task 6.3 — FPGA Fit, Sync-BRAM Inference & 100 MHz Timing Closure

## 1. Full-SoC Place-and-Route Summary (`SetunECPIX5SoC`, `R=4, L=64`)

- **Target Device:** Lattice ECP5-5G `LFE5UM5G-85F-8BG554C` (`-nodsp`, `seed=1`, `sys_clk = 100.0 MHz`)
- **Achieved `sys_clk` Fmax:** **`101.42 MHz`** (`sys_wns_ns = +0.14 ns`, zero negative slack across all clocks)
- **Achieved `crg_clkout1` (`init`, 25 MHz) Fmax:** **`379.08 MHz`** (`wns_ns = +37.362 ns`)
- **Logic Utilization:** **`28,358 / 83,640 LUT4`** (`33.9%`), **`10,833 / 83,640 TRELLIS_FF`** (`13.0%`)
- **Synchronous BRAM Utilization:** **`34 / 208 DP16KD`** (`16.3%`, `0` async `TRELLIS_DPR16X4` LUTRAM)
- **DSP Utilization:** **`0 / 156 MULT18X18D`** (`nodsp = true`)
- **Reproducible Bitstream SHA-256 (`seed=1`):** `c70ab97b2394e77a5e55fb98cd09ac76e5d5e147fd9dc5fe2c7a561b411fcc6d`

## 2. Cyclone V Synthesis Summary (`SetunDE10NanoSoC`, `R=4, L=64`)

- **Target Device:** Intel Cyclone V SE `5CSEBA6U23I7` (`synth_intel_alm -family cyclonev -nodsp`)
- **Utilization:** ~`18.6k / 83,820 ALUTs` (`22.2%`), **`47 M10K`** synchronous BRAMs, **`0 DSPs`**.

## 3. Critical-Path Closure Progression (`33.46 MHz` -> `101.42 MHz`)

1. **Synchronous `DP16KD` / `M10K` BRAM Inference (`19 -> 34 DP16KD`, `-20k LUT4`):**
   Replaced asynchronous LUTRAM activation reads in `TernaryTile` with a 1-cycle synchronous read port (`act_rd_port`) aligned to a 1-stage input register for `trits`/`scales`/`last`.
2. **Pipelined 0-DSP Shift-Add Multipliers (`GroupAccumulateScale`, `Requantize`, `TernaryAccel`):**
   Replaced monolithic combinational `*` operators under `-nodsp` (`49 MHz` / `6,017 LUT4` in `Requantize`) with 4-bit nibble partial-sum pipeline stages (`< 1,500 LUT4`, `> 125 MHz` out-of-context).
3. **Registered `TernaryAccel.dma_wb` Master & Read-Capture Pipeline (`81.70 -> 94.98 MHz`):**
   Drove Wishbone DMA master signals (`cyc`, `stb`, `we`, `sel`, `adr`, `cti`) directly from flip-flops and registered incoming `dma_wb.dat_r` (`wb_rx_dat`) before the 512-bit `DP16KD` activation write mux and scale/trit FIFOs.
4. **Registered Wishbone-to-LiteDRAM Boundary (`94.98 -> 97.42 MHz`):**
   Inserted `_WishboneRegSlice` between `InterconnectShared` and `LiteDRAMWishbone2Native` (using its native 32-to-64-bit `_init_burst_upconverter`) plus `ControllerSettings(cmd_buffer_buffered=True)`.
5. **Pre-Registered Stripe Targets & BRAM Read-Enable Decoupling (`97.42 -> 101.42 MHz`):**
   Registered `stripe_target_rows`, `in_rows_active`, and `flush_row_off_r` ahead of each stripe edge and gated `sr_ports.re` and `align_*` payload registers solely by `align_ready`, eliminating a `5.34 ns` cross-chip `DP16KD` boomerang route.
