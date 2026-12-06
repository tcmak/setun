# Next Up

- **Current Focus:** DE10-Nano Silicon Bring-Up (`6.5`, `6.6`, `7.2b`, `7.3b`, `7.4b`, `8.3b`)
- **Completed Pre-Silicon Season 4 Milestones (100% COMPLETE):**
  - **Track A (`7.1`, `7.2a`, `7.3a`, `7.3c`, `7.3d`, `7.4a` COMPLETE pre-board)**
  - **Track D (`8.1a`, `8.1b`, `8.1c`, `8.2`, `8.3a` COMPLETE pre-board)**
  - **Track E (`4.9`, `8.4` COMPLETE pre-board)**
- **Immediate Silicon Bring-Up Checklist:**
  1. Install Intel Quartus Prime Lite (+ Cyclone V `.qdz`) and run `python3 scripts/fpga_build.py --board de10nano --toolchain quartus --strict-timing --archive`.
  2. Boot DE10-Nano Linux (`mem=512M` + U-Boot `bridge_enable_handoff`), configure `setun_de10nano.rbf` / `.sof`, and run `M0` (`6.5`, `6.6`) then `M1` (`7.2b`..`8.3b`).
