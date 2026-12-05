# Next Up

- **Current Focus:** DE10-Nano Silicon Bring-Up (`6.5`, `6.6`, `7.2b`, `7.3b`, `7.4b`, `8.3b`) & `8.1c` Flat Binary Edge ABI Exporter
- **Completed Pre-Silicon Milestones:**
  - **`7.3d` (DE10-Nano Pre-Silicon Closure COMPLETE):** `WishboneBurstToAvalonMM` fences SoC `0x4000_0000..0x5FFF_FFFF` to reserved physical DDR `0x2000_0000..0x3FFF_FFFF` (`base_word_offset = 0x0800_0000`); `AvalonMMSlaveToWishboneMaster` exposes CSRs to HPS `lwhps2fpga` (`0xFF20_0000`) with `4096`-cycle watchdog; `scripts/fpga_build.py --board de10nano --toolchain quartus` emits scripted `setun_cyclonev_hps.qsys` + `.sof`/compressed `.rbf` + TimeQuest STA gates.
  - **Track A, Track D (`8.1a`, `8.1b`, `8.3a`), Track E (`4.9`, `8.4`) COMPLETE pre-board.**
- **Immediate Next Steps:**
  1. Install Intel Quartus Prime Lite & run `python3 scripts/fpga_build.py --board de10nano --toolchain quartus --strict-timing --archive` to build `setun_de10nano.{sof,rbf}`.
  2. Boot DE10-Nano Linux (`mem=512M` + U-Boot `bridge_enable_handoff`), load `.rbf`/`.sof`, and run `setun run models/m0_toy.ttape --backend board` (`6.5`).
