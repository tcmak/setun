# Next Up

- **Current Focus:** Season 4 — `7.3d` Pre-Silicon DE10-Nano HPS Bridge, Physical DDR Offset & Quartus Bitstream Flow
- **Active Sub-Steps (`7.3d`):**
  1. **`7.3d` Part 1 (Bridges & Target SoC):** `WishboneBurstToAvalonMM(base_word_offset=0x0800_0000)` + `AvalonMMSlaveToWishboneMaster` (`lwhps2fpga` `0xFF20_0000`) in `SetunDE10NanoSoC` + Verilator co-sim test.
  2. **`7.3d` Part 2 (Quartus/Qsys Build Flow):** Scripted `setun_cyclonev_hps.qsys` (`altera_hps` + `altera_avalon_mm_bridge`) and `--toolchain quartus` `.sof`/compressed-`.rbf`/STA pipeline in `scripts/fpga_build.py`.
- **Subsequent Pre-Board / Silicon Queue:** `8.1c` (flat binary `.sched.bin`/`.weights.bin` edge ABI), then DE10-Nano silicon bring-up (`6.5`, `6.6`, `7.2b`, `7.3b`, `7.4b`, `8.3b`).
