# Next Up

- **Current Focus:** DE10-Nano Silicon Bring-Up (`6.5`, `6.6`, `7.2b`, `7.3b`, `7.4b`, `8.3b`)
- **Completed Pre-Silicon Milestones (100% COMPLETE):**
  - **Dual-Target >= 105 MHz Strict 0-DSP Timing Closure (`ADR-017` COMPLETE):** DE10-Nano Quartus 4-corner `-40C..+100C` STA at **`105.64 MHz`** (`WNS = +0.534 ns`, `.sof` + compressed `.rbf` + `build/fpga/de10nano/csr.json` archived) and ECPIX-5 `nextpnr-ecp5` at **`105.53 MHz`** (`WNS = +0.524 ns`, `.bit` archived).
  - **Track A (`7.1`, `7.2a`, `7.3a`, `7.3c`, `7.3d`, `7.4a` COMPLETE pre-board)**
  - **Track D (`8.1a`, `8.1b`, `8.1c`, `8.2`, `8.3a` COMPLETE pre-board)**
  - **Track E (`4.9`, `8.4` COMPLETE pre-board)**
- **Immediate Silicon Bring-Up Checklist (DE10-Nano):**
  1. Copy `build/fpga/de10nano/gateware/output_files/setun_de10nano.rbf` and `build/fpga/de10nano/csr.json` (note: use the DE10-Nano `csr.json` where `ctrl=0x000` and `ternary_accel=0x1000`, not `SimSoC`'s `reports/csr.json`) to the DE10-Nano SD card / rootfs.
  2. Configure U-Boot to load `setun_de10nano.rbf`, run `bridge_enable_handoff`, and boot Linux with `mem=512M` (reserving physical DDR3 `0x2000_0000..0x3FFF_FFFF`).
  3. Run `M0` hardware parity & 256-token soak (`6.5`, `6.6`) and `M1` (`7.2b`, `7.3b`, `7.4b`, `8.3b`) via `--backend board --csr-json csr.json --board-uri 'devmem:///dev/mem?csr_phys=0xff200000&ram_phys=0x20000000&ram_size=0x20000000'`.
