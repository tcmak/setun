# Setun Silicon Results & Roofline Analysis (`Tasks 6.6, 7.5, 7.6 & 8.3b`)

Reproduced from committed [`reports/`](../reports/) artifacts on physical **Terasic DE10-Nano** (`5CSEBA6U23I7`) silicon and `nextpnr-ecp5` / Quartus STA flows.

## 1. Dual-Target `0-DSP` Synthesis & Timing Closure (`Task 6.3` / `ADR-017`)

| Target | Device | Toolchain | Config | Logic | FFs | Sync BRAM | DSPs | `Fmax` (`WNS`) |
|---|---|---|---|---:|---:|---:|---:|---:|
| **DE10-Nano** | `5CSEBA6U23I7` | Quartus `25.1std` | `4x64`, `G=128`, `4096x4096` | **`9,580/41,910` ALMs (`22.9%`)** | `11,364` | **`81/553` M10K (`14.6%`)** | **`0/112`** | **`104.60 MHz`** (`+0.440 ns`) |
| **ECPIX-5** | `LFE5UM5G-85F` | `yosys`+`nextpnr` | `4x64`, `G=128`, `2048x2048` | **`30,743/83,640` LUT4 (`36.8%`)** | `12,621` | **`48/208` DP16KD (`23.1%`)** | **`0/156`** | **`105.53 MHz`** (`+0.524 ns`) |

## 2. Silicon Benchmarks & 1-Hour Soak (`100.00 MHz` `sys_clk`, `0` DSPs)

| Rung | Geometry | DDR3 Arena | HW Prefill | HW Decode | HW TTFT | Decode Bus Util / BW | PPL (`hw`/`int`/`fp32`) | Parity & Soak |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`M0`** | `2`L, `d=128` | `0.20 MiB` | **`5,051.65 tok/s`** | **`3,422.98 tok/s`** | **`0.3959 ms`** | `75.50%` / `301.98 MB/s` | `100.54`/`100.54`/`100.55` | `561/561` ops, `256`-tok soak |
| **`M1`** | **`700M`** (`24`L) | **`172.12 MiB`** | **`11.87 tok/s`** | **`2.01 tok/s`** | **`758.03 ms`** | **`91.57%` / `366.28 MB/s`** | **`19.5144`/`19.5144`/`19.1094`** | `822/822` ops, `320/320` tok, **`1`-hr soak** |

- **1-Hour Soak (`Task 7.5`, [`reports/soak_m1_de10nano.md`](../reports/soak_m1_de10nano.md)):** `3703.4 s` (`30` x `64` = **`1,920` tokens**, **`325,440` GEMVs**, **`354.30 GB`** DDR3 at **`90.98%`** / **`363.92 MB/s`**), **`0` mismatches/errors**, post-soak PPL **`34.9998`** bit-exact.
- **vs. Phase 1 CPU Baseline ([`docs/baselines.md`](baselines.md)):** Core `i5-8500T` (`1,881 MiB` RSS) runs integer `M1` at `1.05 tok/s`; `0-DSP` Cyclone V achieves **`2.01 tok/s` HW decode (`1.91x`)** and **`11.87 tok/s` prefill**.

## 3. Roofline Bandwidth Analysis & Top-Three Gap Breakdown (`Task 7.6`)

Each `M1` single-token decode step (`24` layers x `7` projections = `168` GEMVs) moves **`182,218,752` B (`45,554,688` 32-bit beats)**:

| Traffic Component | Exact Bytes / Token | 32-Bit Beats | Share |
|---|---:|---:|---:|
| Packed `2`-bit ternary weights (`168` projs) | `169,869,312` | `42,467,328` | `93.22%` |
| Per-group `uint16` scales (`G = 128`) | `10,616,832` | `2,654,208` | `5.83%` |
| Input `int8` activations (`ctrl.reuse_acts=1` eliding `K,V,Up`) | `208,896` | `52,224` | `0.11%` |
| Output `int32` accumulators (`req_enable=0`, `380,928` rows) | `1,523,712` | `380,928` | `0.84%` |
| **Total Per Decode Token** | **`182,218,752` B (`173.78 MiB`)** | **`45,554,688`** | **`100.00%`** |

- **32-Bit `100.00 MHz` Wishbone Roofline (`400.00 MB/s`):** `400.00 MB/s / 182.218752 MB/tok =` **`2.1952 tok/s`** (`45,554,688` cycles/tok).
- **Measured Cyclone V Decode:** `100e6 Hz / 49,748,289 cycles/tok =` **`2.0101 tok/s`** (**`91.57%` of roofline**, **`366.28 MB/s`**).

### Top Three Causes of the Remaining `8.43%` (`4,193,601` Cycles/Token) Gap

1. **Interleaved `w_addr` <-> `s_addr` DDR3 Bank Precharge & Prefetch Turnaround (`~2.20M` cycles, `~4.4%`):** Alternating `256`-word weight bursts and `128`-word scale bursts exits sequential `warm` continuation (`~105k` switches/tok), paying `rdata_fifo` rewarm + DDR3 `tRP + tRCD` latency (~20 cycles).
2. **Single-Word Non-Burst `int32` Output DMA Writes (`~1.52M` cycles, `~3.1%`):** `380,928` wide `int32` output words/tok (`req_enable=0`) traverse single-beat `s_state` + `cmd_pipe` handshakes (~4 overhead cycles/word).
3. **Per-Projection Pipeline Fill/Drain & Periodic DDR3 `tRFC` Refresh (`~0.47M` cycles, `~0.9%`):** `168` CSR launches x `TernaryTile` fill/tail drain plus JEDEC `7.8 us` DDR3 auto-refresh stalls.

### Scaling Headroom & Reproducibility (`Task 8.3b`)

- **On-SoC Cortex-A9 Execution (`8.1c`):** Remote `eb-tcp://` gives `0.46 tok/s` wall-clock due to Ethernet RTT; running locally on Cortex-A9 via `setun export-edge` tracks the `~2.0 tok/s` hardware rate.
- **Wide `128`/`256`-Bit `f2h_sdram0` DMA:** `TernaryTile` (`R=4, L=64`) consumes `128 bits/cycle` (`1.60 GB/s`), and Cyclone V's `f2h_sdram0` supports `256`-bit bursts into the `3.20 GB/s` `DDR3-800` controller—unlocking **`~8–12+ tok/s`** with **`0` DSPs**.
