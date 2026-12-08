Architecture Decision Records (ADRs)

ADR-001: Execution Model
Status: Provisional (Decide at start of Track B)
Decision: Fixed NPU overlay + binary command stream.

ADR-002: Activation Precision and Granularity
Status: Accepted (2026-11-29 — Validated on M1 `1bitLLM/bitnet_b1_58-large` in Task 1.8)
Decision: Dynamic per-token symmetric signed `int8` activations (`[-127, 127]` quantized via `s_x = max(|x|) / 127` on a full `[-128, 127]` `A = 8` hardware datapath), paired with `16`-bit group partial sums (`G <= 128`) and `32`-bit/`48`-bit row accumulators (`0` DSPs in `TernaryDot`).
Evidence & Trade-offs (docs/NUMERICS.md §7): Evaluated across `100` teacher-forced tokens on `1bitLLM/bitnet_b1_58-large` (`FP32 PPL = 21.9004`), `dynamic_per_token_int8` achieves `PPL = 22.1545` (`+1.16% <= +2.0%` Gate 1 ceiling) and `98.00%` top-1 agreement (`>= 95.0%` Gate 1 floor) at `41.83` Cyclone V ALUT/MAC (`74.08` ECP5 LUT4/MAC, `ADR-004`). Rejected alternatives: `static_int8` (`+0.07%` PPL on in-domain prompts, `40.5` ALUT/MAC, rejected due to unseen-prompt outlier clipping risk); `dynamic_per_group_int8` (`-0.15%` PPL, `99.00%` top-1, rejected due to `+40%` LUT cost at `58.4` ALUT/MAC for per-group `u16 x u16` scale combining); `fp16_passthrough` (`-0.00%` PPL, `100.00%` top-1, rejected due to `4.4x` floating-point adder-tree LUT blowup at `~185` ALUT/MAC, which exceeds ECP5-85F and Cyclone V 80% LUT budgets at `L=64, R>=4`).

ADR-003: Internal Weight Format, Bit-Packing Endianness, and TTAPE v1 Alignment
Status: Accepted (Container migrated to canonical TTAPE v1 in Task B2; see ADR-014)
Decision:
Encoding: 2-bit trits {00: 0, 01: +1, 10: -1, 11: reserved} with parametric group size G ∈ {64, 128, 256}.
Packing Endianness (LSB-First): Trits are packed little-endian within each byte and across wide bus beats (trit[0] in bits[1:0], trit[1] in bits[3:2], ..., trit[i] in bits[2*i + 1 : 2*i]). This matches TTAPE v1 §3.1 bit-for-bit.
Reserved Code (11) Handling (Contract vs. Defense-in-Depth): Loader rejection is the normative contract (setun/ref/format.py rejects any tape containing 0b11 with TTAPE_ERR_RESERVED_TERNARY_CODE or non-zero tail padding with TTAPE_ERR_NONZERO_PADDING before weights become hardware-visible). The hardware TernaryDot combinational mux aliases 0b11 -> 0 strictly as silicon defense-in-depth (deterministic safe fallback against uninitialized BRAM/FIFO beats), never as an accepted encoding.
Container Framing: Interim STNW framing has been retired in favor of canonical TTAPE v1 (magic "TTAP", 0x50415454 LE) owned by TernaryTape.jl (third_party/TernaryTape/spec/ttape-v1.0.md); see ADR-014.

ADR-004: Ternary Matmul Micro-Architecture (0-DSP Default, Opt-In Row DSP)
Status: Accepted at S1.end (2026-11-14); Amended 2026-11-24 (0-DSP default, non-Xilinx ECP5 + Cyclone V baseline)
Decision: Multiplier-free add/sub tree in TernaryDot (0 DSPs per ternary MAC lane) paired with GroupAccumulateScale defaulting to 0 DSPs (Yosys -nodsp LUT multiplier for TTAPE-grouped u16 scales, or shift-only mode for TTAPE-core power-of-two tapes) and supporting opt-in 1 hard 18x18 DSP per row (--use-dsp) when hard DSP slices are abundant.
Evidence: On canonical L=64, G=128, A=8 TernaryRow, Yosys synth_ecp5 measures 4,741 LUT4 / 0 MULT18X18D (74.08 LUT4/MAC) in default -nodsp mode vs. 3,942 LUT4 / 1 MULT18X18D in --use-dsp mode, and synth_intel_alm -family cyclonev measures 2,677 ALUT / 0 MUL18X18 (41.83 ALUT/MAC) vs. 1,921 ALUT / 1 MUL18X18. On Lattice ECP5-85F (83,640 LUT4), 80% pure LUT fabric fits 14 rows (896 MACs/cycle, [EXTRAPOLATED from R=1]), exceeding the 305 MACs/cycle external DDR3 weight-streaming ceiling (1.6 GB/s at 20.99 MHz governing TernaryAccel Fmax).

ADR-005: Control Plane
Status: Provisional (Decide in Track B)
Decision: Host-driven in Seasons 1–3; command sequencer in Track B.

ADR-006: First Real Model (`M1`) and Multi-Tier Board Compatibility Matrix (Tasks 1.1 & 7.1)
Status: Accepted (2026-11-29)
Decision:
1. Default Cross-Board Benchmark Checkpoint (`M1`): `1bitLLM/bitnet_b1_58-large` (`700M`, MIT license, native 1.58-bit ternary `{-1, 0, +1}`, `L=24, d=1536, ffn=4096, V=32002`, RMSNorm + SubLN + SwiGLU). Its `TTAPE-grouped` (`G=128`) ternary DDR footprint is `174.12 MiB` in Track A hybrid mode and `221.00 MiB` in Track B full-on-chip mode (tied embeddings) (including FP16 embeddings + `ctx=1024` KV cache + `2 MiB` DMA buffers), fitting comfortably inside both `512 MiB` ECPIX-5 and `1,024 MiB` DE10-Nano DDR3 budgets while exercising genuine `0b00` zero-trit hardware paths (`ADR-013 <= 1B` gate).
2. Supported Multi-Tier Model Family (`scripts/hf_bitnet_to_ttape.py`): Converter and runtime remain generic across open 1.58-bit/1-bit HF `safetensors` checkpoints without modifying frozen `third_party/TernaryTape` (`TTAPE v1.0`): `tiiuae/Falcon-E-1B-Base` (`1B`, Apache-2.0, fits `512 MiB` & `1 GiB`), `prism-ml/Bonsai-1.7B` (`1.7B` Qwen3 GQA+QK-norm, `359.00 MiB` hybrid fits `512 MiB` ECPIX-5 & `1 GiB` DE10-Nano), and `microsoft/bitnet-b1.58-2B-4T` (`2.4B`, MIT, `529.93 MiB` hybrid fits `1 GiB` DE10-Nano).

ADR-007: FPGA Board Selection & Non-Xilinx Dual-Target Strategy (Task 6.1)
Status: Accepted (2026-11-27)
Decision: Start with two desk-sized DDR3 targets via `make fpga-build BOARD=ecpix5|de10nano`:
1. Primary Open-STA & Bitstream Target (`BOARD=ecpix5`): LambdaConcept ECPIX-5 (France; Lattice ECP5-5G `LFE5UM5G-85F-8BG554C` speed -8, 83,640 LUT4, 208 DP16KD, 156 MULT18X18D; 512 MB 16-bit DDR3 via LiteDRAM `ECP5DDRPHY` + RGMII GbE + FT2232H USB-C; 100% open `yosys` + `yowasp-nextpnr-ecp5` + `yowasp-ecppack` flow in `.venv`/CI; ~EUR 329 / ~GBP 280 ex-VAT, currently backordered direct).
2. Primary Stocked UK Silicon Target (`BOARD=de10nano`): Terasic DE10-Nano `P0496` (Taiwan; Intel Cyclone V SE `5CSEBA6U23I7`, 41,910 ALM / 83,820 ALUT, 553 M10K, 112 DSPs; 1 GB 32-bit DDR3-800 + GbE via hardened Cortex-A9 HPS AXI bridge with decoupled fabric PLL; CI utilization via `yosys synth_intel_alm` + bitstream/STA via free Quartus Prime Lite; ~GBP 245 in UK stock). Radiona ULX3S-85F (~GBP 207) is deferred due to 32-64 MB SDR SDRAM and onboard ESP32.

ADR-008: HBM Board Selection
Status: Not planned (North star)

ADR-009: Hardware Description Language (Migen)
Status: Accepted at S1.end (2026-11-14)
Decision: Write RTL cores under setun/accelerators/ in Migen for Native LiteX/LiteDRAM/CSR integration, verified via Migen simulation and cocotb + Verilator.

ADR-010: License and Project Name
Status: Accepted (2026-10-17)
Decision: BSD-2-Clause license; package and CLI named setun.

ADR-011: Hardware Group-Scale Representation
Status: Accepted for Season 1 (Task 1.4a / 2.2b)
Decision: Pre-converted 16-bit unsigned fixed-point mantissa (uint16) per group, paired with a shared per-row (or per-tensor) right-shift exponent (shift).

ADR-012: Host Toolchain & Environment Pinning (Task 0.2a; Amended in Task C1.1b)
Status: Accepted for Season 1; Amended 2026-11-20
Decision: Native Ubuntu/Debian (WSL2) system packages via apt (verilator, yosys) combined with a local Python virtual environment (.venv, including migen==0.10.0 and yowasp-nextpnr-ecp5==0.11.1.0.post826 providing deterministic nextpnr-ecp5 0.11.1 + prjtrellis ECP5 chipdbs without requiring root) pinned via toolchain.lock and verified by make doctor. Containerization (Dockerfile) is deferred to Task 0.2b.

ADR-013: Cross-Portfolio Mythos-Loop Alignment & Season 3 HIL Parity Runner
Status: Accepted (2026-11-18)
Decision: Align Setun's synthesis, real-model evaluation, and board bring-up gates with the cross-repo VeriObjC / TernaryTape / veriStream-mythos loop:
1. Task 2.6 characterizes Lattice ECP5 (yosys synth_ecp5 + nextpnr-ecp5) and Intel Cyclone V (yosys synth_intel_alm) with 0-DSP (-nodsp) as the default baseline so ADR-007 board selection uses measured non-Xilinx multi-vendor data without extrapolating ECP5 timing onto synth-only Cyclone V rows.
2. Season 4 Track A enforces a real-checkpoint PTQ quality gate (perplexity / probe accuracy on <= 1B weights) prior to the M1 demo, splitting hardware vs. QAT research tracks if generic PTQ collapses.
3. Season 3 board bring-up (Etherbone / litex_server) doubles as the portfolio Hardware-in-the-Loop (HIL) parity runner against shared TTAPE golden fixtures.

ADR-014: Canonical TTAPE v1 Container Adoption (TTAPE-core & TTAPE-grouped)
Status: Accepted (2026-11-20, Task B2; promoted to frozen spec-v1.0 in Task C1.3)
Decision:
1. Single Spec & Fixture Source of Truth: Setun vendors TernaryTape.jl (via HTTPS submodule at third_party/TernaryTape, pinned at spec-v1.0) and removes duplicated wire-format tables from docs/FORMAT.md.
2. Supported Profiles: Setun's default loader gate (reader_profile="grouped") supports both TTAPE-core (flags bit 2 = 0, per-layer s16 power-of-two shift scales in 0x0002 executed in 0-DSP shift mode) and TTAPE-grouped (flags bit 2 = 1, section 0x0006 group_scales_u16 carrying explicit group_size G in {64, 128, 256}, shared uint8 shift in [0, 30], and row-major uint16 scale mantissas).
3. Fail-Closed Extended Gate: Tapes carrying host-only section 0x0007 (fp32_aux) or host layer kinds {6, 7} (TTAPE-extended) are rejected fail-closed with TTAPE_ERR_UNSUPPORTED_PROFILE under Setun's hardware-targeted "grouped" profile, and accepted only when host callers explicitly request reader_profile="extended".

ADR-015: TernaryTile Multi-Row Stream Contract, Ragged Tail Framing, and Backpressure Safety
Status: Accepted (2026-11-21, Task 2.4)
Decision:
1. Lockstep R-Row Sink Endpoint: TernaryTile(rows=R, lanes=L, group_size=G) exposes a LiteX stream.Endpoint sink carrying lockstep packed trits (R * 2 * L bits, row 0 in LSBs) and per-row group scales (R * 16 bits, row 0 in LSBs), with sink.last marking the final K-slice beat of an R-row stripe. Shared int8 activations (up to max_k >= 2048) live in an inferred BRAM/LUTRAM Memory(width=L * act_bits, depth=max_k // L) and broadcast to all R TernaryRow engines simultaneously.
2. Serialized 1-Row/Cycle Source Endpoint via R-Deep Shadow Buffer: Completed row accumulators latch into an R-deep shadow buffer and drain at 1 row/cycle over a LiteX stream.Endpoint source (payload: signed acc_bits result, 16-bit row_idx; packet framing: source.last). Programmable round-half-up shift (0..30) is applied once after the R-to-1 shadow-buffer mux rather than duplicated across all R rows, keeping tile wrapper overhead within the <= 10% LUTs/MAC baseline gate.
3. Full Backpressure Safety (ceil(K/L) < R and source.ready == 0): Non-final stripe beats (sink.last == 0) stream at full line rate while the shadow buffer drains the previous stripe, achieving >= 95% of R * L MACs/cycle whenever ceil(K/L) >= R. On sink.last == 1, sink.ready stalls cleanly whenever a prior row_last commit is in flight (1-cycle TernaryRow latency) or the shadow buffer still holds undrained valid rows that do not finish draining on the current cycle.
4. Ragged Tail & source.last Framing (N % R != 0 and num_rows == 0 guard): Padded tail lanes (row_idx >= num_rows) are skipped automatically without asserting source.valid, source.last == 1 asserts strictly on the final valid row (row_idx == num_rows - 1), and num_rows == 0 is guarded so row_idx == num_rows - 1 never underflows 0xFFFF.

ADR-016: Four-Layer Hardware Portability, Protocol-Level DRAM Burst Bridges, and Data-Driven Host Transports
Status: Accepted (2026-12-01, Task 7.3c)
Decision:
1. Avoid O(N) Per-Board Hacks via Four Orthogonal Layers: Setun separates (a) one vendor-agnostic TernaryAccel RTL core (0 DSPs, inferred synchronous BRAMs, standard Wishbone B4 CTI=0b010 burst master), (b) reusable protocol-level DRAM burst bridges in setun/soc/bridges.py, (c) data-driven host BusBackend transports in setun/runtime/driver.py configured solely by csr.json and ddr_manifest.json, and (d) strictly two Tier-1 CI reference board targets (targets/de10nano.py and targets/ecpix5.py) plus targets/sim.py.
2. Three DRAM Burst Bridge Archetypes Cover Multi-Vendor Silicon: Rather than per-board DMA logic, setun/soc/bridges.py provides registered-command, pipelined burst adapters hiding 15-25 cycle DRAM latencies behind synchronous read-return FIFOs: WishboneBurstToAvalonMM (Altera/Intel Cyclone V f2sdram, Cyclone 10, Arria 10, EMIF), WishboneBurstToLiteDRAM (Lattice ECP5, CertusPro-NX, and any soft LiteDRAMNativePort board), and WishboneBurstToAXI4 (Phase 9 Agilex 7 HBM2e and PolarFire SoC).
3. Bring-Your-Own LiteX Board API: Upstream litex-boards already maintains 150+ FPGA board definitions; Setun exposes attach_ternary_accel(soc, ...) so third-party cards integrate in ~15 lines of Python without expanding Setun's maintained target matrix.
4. Generic SoC Linux /dev/mem Transport (DevMemBackend): On heterogeneous SoC FPGAs (DE10-Nano Cortex-A9 lwhps2fpga, PolarFire RISC-V, Agilex Cortex-A53), host Python maps CSR and reserved physical DDR windows via devmem:// URI parameters without hardcoding vendor memory maps inside setun/runtime/.

ADR-017: Cyclone V Industrial (-40C..+100C) 100 MHz STA Closure & TernaryDot Tree Rebalancing
Status: Accepted (2026-12-07, Task 6.3 / DE10-Nano Quartus STA Gate)
Decision:
1. First-Principles RTL Closure Over Constraint Relaxation: On Terasic DE10-Nano (`5CSEBA6U23I7`, Cyclone V SE `-I7` Industrial `-40C..+100C`), 4-corner TimeQuest STA (`Slow/Fast 1100mV` at `+100C` and `-40C`) exposed three critical cones that passed single-corner ECP5 `-8` (`101.42 MHz`) and Cyclone V `+100C` (`101.47 MHz`) yet missed `-40C` (`74.19 MHz` initial -> `96.35 MHz` after SoC pipelining). Rather than relaxing the `100.00 MHz` target or narrowing junction temperature limits, Setun closes all four industrial PVT corners at `0` DSPs in RTL:
   a. `TernaryAccel` Launch & Fanout Pipelining (`setun/soc/ternary_accel.py`): Added a 1-cycle `_DMA_ACT_PREP` burst-launch state, replaced the 17-bit `(k_cols + G - 1) >> g_shift` and 22-bit `batch_total_slices` ripple-carry chains with carry-free power-of-two `ceil(k / G)` plus a 16-entry compile-time `k_lim_for_b` threshold LUT, lifted ~240 datapath registers above `If(start_err_mask != 0)` on `start_sig` so `start_err_mask` fans out only to 13 local control flip-flops, and isolated final 2:1 `stripe_adv` muxes with `(* keep *)`.
   b. Cycle-Preserving `TernaryDot` Adder-Tree Rebalancing (`setun/accelerators/ternary_dot.py`): Shifted the `pipeline_depth == 2` mid-tree register tap from `(total_levels - 1) // 2` (`lvl = 2` for `L = 64`) to `max((total_levels - 2) // 2, 0)` (`lvl = 1` for `L = 64`), accounting for the Stage-0 per-lane 2's-complement negation (`{-x, 0, +x}`) carry chain and 4-row activation broadcast ahead of `lvl = 0`. Stage 1 (`broadcast + negate + 2 adder levels`) and Stage 2 (`4 local row-internal adder levels`) are now delay-balanced while preserving exact 2-cycle `TernaryDot` / 8-cycle `TernaryTile` latency and bit-for-bit output parity.
   c. Datapath Payload `reset_less=True` (`setun/accelerators/{ternary_dot,tile}.py`): Marked internal streaming payload registers (`s0_trits`, `s0_scales`, `s1_acts`, `s1_trits`, `s1_scales`, and mid-tree `tree_l*_reg`) `reset_less=True` while retaining synchronous `sys_rst` and `clear` resets on all `valid`/`last` framing registers, eliminating >1,300-FF `SCLR` control-set trees and unblocking physical-synthesis retiming without altering reset behavior.
2. Scripted Headless Qsys HPS + Multi-Corner TimeQuest Sign-Off (`scripts/fpga_build.py`): `fpga_build.py --board de10nano --toolchain quartus --strict-timing` generates the Cyclone V `altera_hps` wrapper (`32`-bit Avalon-MM `f2h_sdram0` DDR3-800 + `h2f_lw_axi_master` CSR bridge) via `qsys-script`/`qsys-generate`, emits both JTAG `.sof` and compressed U-Boot/Linux FPGA-Manager `.rbf` images, and enforces `0` DSPs plus `divclk >= 100.00 MHz` (`WNS >= 0.0 ns`) across all TimeQuest `Fmax Summary` and `Setup Summary` corners.
