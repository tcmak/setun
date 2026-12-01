# Task 7.3 Memory-System Tuning Report

| Configuration | Trit / Scale Burst | RegSlice Burst Hold | Shared-Act Reuse | DDR3 Model Util | SimSoC RTL Util | Gate (`>= 70.0%`) |
|---|---|---|---|---:|---:|---|
| Pre-7.3 Baseline | `64` / `32` w | `False` | `False` | `20.12%` | `49.58%` | FAIL |
| **Task 7.3 Tuned** | **`256` / `128` w** | **`True`** | **`True`** | **`87.66%`** | **`97.65%`** | **PASS** |

## Protocol-Level DRAM Burst Bridges & SoC Bring-Up (`7.3c` / `ADR-016`)

To guarantee `>= 70%` sustained streaming bandwidth across multi-vendor FPGAs without board-specific hacks inside `TernaryAccel`, `setun/soc/bridges.py` provides registered-command, pipelined burst adapters verified in Verilator against **20-cycle DRAM CAS/controller latency + LFSR backpressure stalls** (`tests/unit/test_dram_bridges_7_3c.py`):

- **`WishboneBurstToAvalonMM` (`targets/de10nano.py`):** Replaces single-beat `burstcount=1` reads with pipelined `16`-word Avalon-MM bursts (`max_inflight_words=48`), synchronous `readdatavalid` FIFO buffering, and sequential `warm` burst continuation across adjacent `256`-word DMA bursts (`>= 70%` measured Verilator SoC utilization at 20-cycle SDRAM latency).
- **`WishboneBurstToLiteDRAM` (`targets/ecpix5.py`):** Replaces `_WishboneRegSlice` + 1-command `LiteDRAMWishbone2Native` with pipelined `LiteDRAMNativePort` command lookahead (`max_inflight_cmds=12`) and wide `128`-bit subword unpacking (`>= 70%` measured Verilator SoC utilization at 20-cycle DDR3 CAS latency).

### Terasic DE10-Nano Bring-Up Contract (Cyclone V HPS DDR3)
1. **U-Boot Handoff & Upper-DDR Reservation:** Ensure U-Boot executes `run bridge_enable_handoff` (releasing `fpga2sdram` reset so `o_waitrequest` deasserts) and boots ARM Linux with `mem=512M`, reserving physical `0x2000_0000..0x3FFF_FFFF` (`512 MiB`) exclusively for Setun's `172.14 MiB` `.ttape` arena and scratch buffers.
2. **On-SoC Zero-Copy `/dev/mem` Transport (`DevMemBusBackend`):** Run on Cortex-A9 Linux via `--backend board --board-uri "devmem:///dev/mem?csr_phys=0xff200000&ram_phys=0x20000000&ram_size=0x20000000"` alongside `--ddr-manifest` to bypass UART serial overhead completely.
