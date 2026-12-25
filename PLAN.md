# Setun — Project Plan (Seasons & Gates)

Draft 0.4 · 2026-11-21 · companion to [README.md](README.md) · full task catalogue: [docs/phases.md](docs/phases.md) · ADRs: [docs/decisions.md](docs/decisions.md)

---

## Season 1 (`S1`): Foundations & Single-Row Ternary Engine (COMPLETE)

**Goal:** Stand up the reproducible verification/synthesis harness (**Gate 0**) and characterize a bit-exact single-row ternary dot + group scale engine (**Gate 2 / G1**).

- [x] **Block A — Repo Skeleton, Format & Numerics:** `0.1`, `0.2a` (`toolchain.lock` + `scripts/doctor.py`), `0.5a` (`tests/sim_helper.py`), `0.6a` (`make ci`), `1.3a` (`setun/ref/format.py` + `docs/FORMAT.md`), `1.4a` (`setun/ref/ops.py` + `docs/NUMERICS.md`).
- [x] **Block B — LiteX SimSoC & First Cocotb Testbench:** `0.3` (`targets/sim.py` hello world), `0.5b` (`SyncFIFO` cocotb + Verilator testbench).
- [x] **Block C — `TernaryDot` RTL & Verification:** `2.1` (`setun/accelerators/ternary_dot.py`, 0 DSPs default, balanced adder tree, 1000+ vectors + mid-row `in_valid` bubble resilience).
- [x] **Block D — `GroupAccumulateScale` & `TernaryRow`:** `2.2` (`setun/accelerators/group_scale.py`, 58-case `K × G × L` matrix, ragged `K`, mid-row bubble resilience).
- [x] **Block E — Resource Sweep, Nightly Regression & `S1.end` Gate:** `2.6` (`scripts/resource_report.py` with measured `nextpnr-ecp5` `fmax_mhz`, `reports/resources.md`, `reports/baseline.json`), `2.8` (`tests/unit/test_regression_sweep.py`, $10^5$ Verilator vectors/config), `S1.end` ADR sign-off (`ADR-004`, `ADR-009`, `ADR-014`).

---

## Season 2 (`S2`): Streaming `TernaryTile`, M0 Golden Model & First Token in SimSoC

**Goal:** Build the multi-row `TernaryTile` accelerator, wrap it as a LiteX CSR + DMA peripheral in `SimSoC`, and generate 16 bit-exact tokens from the M0 tiny ternary transformer (**Gate 3**).

### Block A — M0 Reference, `TTAPE` v1.0 & Toy Weights (COMPLETE)
- [x] `1.5` Tiny ternary transformer M0 in pure NumPy (`setun/ref/m0.py`, verified against frozen `TTAPE` `spec-v1.0` and exported `Lux.Chain` grouped fixtures)
- [x] `1.6` Deterministic M0 toy weight generator (`scripts/make_toy.py`, < 1 MB `.ttape`)

### Block B — Tile Datapath RTL *(Note: `setun/accelerators/` is maintainer-owned per `AGENTS.md` unless explicitly delegated)*
- [x] `2.3` Weight unpacker (`setun/accelerators/unpacker.py`: packed beat → `L` trits + aligned group scale stream)
- [x] `2.4` Multi-row `TernaryTile` (`R` parallel rows, shared activation broadcast, `valid`/`ready` backpressure; replace `[EXTRAPOLATED from R=1]` in `reports/resources.{json,md}` with synthesized `R=4` / `R=8` figures)
- [x] `2.5` Output requantization & `int8` saturation
- [x] `2.8b` Extend randomized nightly Verilator regression (`tests/unit/test_regression_sweep.py`) to `TernaryTile`

### Block C — LiteX SoC Integration & DMA
- [x] `0.4` Minimal CSR peripheral stub in `SimSoC` (`setun/accelerators/stub.py`, `targets/sim.py`)
- [x] `3.1a` Single-row `TernaryAccel` LiteX wrapper, `.ttape` composition test & deterministic CSR export (`setun/soc/ternary_accel.py`, `reports/csr.json`, `reports/csr.h`)
- [x] `3.1b` Document CSR register contract (`docs/CSR.md`) and upgrade `TernaryAccel` to wrap multi-row `TernaryTile`
- [x] `3.2` Weight DMA burst reader from SimSoC SDRAM + activation/output scratchpad BRAMs
- [x] `3.2b` Packed `int8` output DMA writer (`4 × int8` rows per 32-bit beat when `req_enable = 1`, byte-masked tail flush for `N % 4 != 0`, matching `act_addr` layout)
  - **Do:** Audit and upgrade the `TernaryAccel` output write path (`setun/soc/ternary_accel.py` and `docs/CSR.md`) when `ctrl.req_enable == 1`: coalesce 4 consecutive `int8` row results into one 32-bit little-endian word (`row 4m+k` at bits `[8k+7 : 8k]`, matching the `act_addr` input activation layout) written to `out_addr + 4*m`. On `last == 1` when `N % 4 != 0`, flush the partial word using Wishbone byte-enable strobes (`sel = (1 << (N % 4)) - 1`) so trailing bytes after `out_addr + N - 1` are never clobbered. Preserve unquantized wide-word writes when `ctrl.req_enable == 0`.
  - **Accept:**
    - [x] Output memory layout for `req_enable == 1` matches `int8[N]` contiguous bytes (`act_addr`-compatible zero-copy layout) for both aligned (`N ∈ {4, 16, 64}`) and ragged (`N ∈ {1, 2, 3, 5, 7, 13}`) row counts
    - [x] Trailing sentinel bytes in SDRAM immediately at `out_addr + N` remain untouched when `N % 4 != 0`
    - [x] `perf_bus_beats` (or bus write counter) confirms exactly `⌈N / 4⌉` output write beats for `req_enable == 1` (4× reduction vs. 1 beat/row)
    - [x] `req_enable == 0` wide accumulator readback remains bit-exact and backwards-compatible

### Block D — Hybrid Decode & Gate 3
- [x] `3.3a` `AccelDriver` Python simulation backend (`setun/runtime/`)
- [x] `3.4` Hybrid M0 decode loop & `setun run` CLI (`setun run <model.ttape> --backend ref|sim --tokens N` in `setun/cli.py`: linear layers on SimSoC `TernaryAccel`, non-linear ops on host, printing token stream + CSR `cycles/tok` and `MB/s` summary)
- [x] `3.5` `setun diff` layer-by-layer mismatch debugger (`setun/cli.py`)
- [x] `3.6` System-sim CI (`make sim-m0`: `setun run` `--backend sim` vs. `--backend ref` 16 tokens bit-exact, including randomized `reset_less` register init and SDRAM wait-state jitter)
- [x] `3.7` End-User Quickstart & Simulation User Guide (`README.md` / `docs/USER_GUIDE.md`: 5-minute walkthrough covering install, `setun run models/m0_toy.ttape --backend sim --tokens 16`, and `setun diff`)

---

## Season 3 (`S3`): First FPGA Board Bring-Up & M0 on Silicon

**Goal:** Synthesize, place-and-route, and run M0 bit-exact on a real DDR-equipped FPGA board at ≥ 100 MHz (**Gate 6**).

- [x] `6.1` Candidate board selection (`ADR-007`, evaluate Lattice ECP5-85F / LambdaConcept ECPIX-5 512MB via open yosys+nextpnr flow vs. Altera Cyclone V / Terasic DE10-Nano 1GB via Quartus Lite + ARM HPS AXI bridge)
- [x] `6.2` Board target & `make fpga-build`
- [x] `6.3` Fit & timing closure (≥ 100 MHz measured `nextpnr` / vendor STA, zero negative slack)
- [x] `6.4` `.ttape` weight loader to board DDR (Etherbone / UARTBone / SD with header + payload FNV-1a verification & MB/s telemetry)
- [x] `3.3b` `AccelDriver` board backend (`setun/runtime/`, zero-migen UDP/TCP Etherbone & UARTBone wired into `setun run --backend board`)
- [x] `6.5` Run M0 on real hardware (`setun run m0.ttape --backend board --tokens 16` bit-exact vs. `--backend ref` + 256-token continuous DDR burst stability soak)
- [x] `6.6` First real tok/s, MB/s, and wall-plug power measurements
- [ ] `6.8` Public hardware showcase & traction release (`docs/results.md` + `README.md` showcase with measured `tok/s`, `MB/s`, LUT/BRAM/0-DSP utilization, and board bring-up photo on ECPIX-5 or DE10-Nano running bit-exact; share with LiteX Discord/mailing list, `r/FPGA`, and Hacker News)

---

## Season 4+: Hardware-Focused Parallel Tracks (`Track A` – `Track E`)

*(Boundary invariant: `setun` consumes strictly `.ttape` containers from `TernaryTape.jl` and never implements GGUF parsers, host language compilers, or HTTP/OpenAI model servers.)*

*(Hardware portability invariant — avoiding $O(N)$ board-specific hacks: `setun` separates (1) one vendor-agnostic `TernaryAccel` RTL core (`0` DSPs, inferred BRAMs, Wishbone `CTI=0b010` bursts), (2) three reusable DRAM burst-protocol bridges in `setun/soc/bridges.py` (`WishboneBurstToAvalonMM` for Altera hard SDRAM/EMIF, `WishboneBurstToLiteDRAM` for LiteDRAM soft controllers, and `WishboneBurstToAXI4` for Phase 9 HBM2e/AXI), (3) data-driven host `BusBackend` transports (`UARTBone`, `Etherbone`, generic Linux `/dev/mem` `mmap`) parameterized strictly by `csr.json` + `ddr_manifest.json`, and (4) strictly two Tier-1 CI reference targets (`de10nano`, `ecpix5`) + `sim`, while exposing `attach_ternary_accel(soc, ...)` for any Bring-Your-Own card in upstream `litex-boards`.)*

- **Track A — Real Dense Model (`M1`) on DDR Board (Gate 1 & Gate 7 / v0.1 Demo):**
  - [x] `1.1` `M1` checkpoint selection (`ADR-006`: `1bitLLM/bitnet_b1_58-large`) and standalone converter `scripts/hf_bitnet_to_ttape.py` (packing native 1.58-bit checkpoints into frozen `TTAPE v1.0` without modifying `third_party/TernaryTape`)
  - [x] `1.2` `M1` reference runtime baseline (`docs/baselines.md` with exact commit hashes, `tok/s`, and RAM)
  - [x] `1.4` `M1` numerics spec & reference ops (`docs/NUMERICS.md` + `setun/ref/ops.py`: `RMSNorm`/`SubLN`, `RoPE`, `SwiGLU` + `ReLU²`, dynamic per-token `int8` absmax, `Softmax`, greedy `argmax`)
  - [x] `1.5b` Golden integer `M1` decoder in NumPy (`setun/ref/`: embeddings, norms, QK-norm, `RoPE`, GQA + KV cache, FFN, head, per-op trace hooks + perplexity gate)
  - [x] `1.7` Golden per-op vector exporter (`tests/vectors/` with SHA-256 manifest, `< 20 MB` committed)
  - [x] `1.8` Activation-precision study on `M1` (`int8` per-token vs. dynamic `int8` vs. `FP16` passthrough; record `ADR-002`)
  - [x] `7.1` `M1` DDR & KV-cache memory budget (`docs/memory_budget.md`: `172.14 MiB` hybrid DDR ≤ `512 MB` ECPIX-5 / `1 GB` DE10-Nano; `--ddr-manifest` preload fast path)
  - `7.2` Hybrid `M1` runner (`setun/runtime/m1_runner.py`: `GEMV` on `TernaryAccel`, non-linear ops on host) & layer-by-layer `setun diff` parity:
    - [x] `7.2a` Pre-board (`ref` & Verilator `sim`): Layer 0 (`20/20` ops on RTL) and all 24 layers (`5,343/5,343` ops via `AccelDriver`) verified bit-exact on `700M` `M1`
    - [x] `7.2b` Silicon (`board`): Verify per-layer & full 24-layer `M1` parity on physical DE10-Nano (`822/822` ops bit-exact)
  - `7.3` DDR memory-system tuning (`≥ 70%` theoretical DDR bandwidth sustained during tile streaming):
    - [x] `7.3a` Pre-board (`sim` & DDR model): `256`/`128`-word bursts, 2-bank activation double-buffering (`ctrl.act_bank`), zero-DMA shared activation reuse (`ctrl.reuse_acts`), `97.65%` Verilator RTL util & `88.40%` DDR model (`docs/bandwidth_tuning.md`)
    - [x] `7.3c` Pre-board DRAM bridge & host-link gap closure (`setun/soc/bridges.py`): replace single-beat `f2sdram` (`burstcount=1`) in `targets/de10nano.py` with pipelined `WishboneBurstToAvalonMM` and single-command `LiteDRAMWishbone2Native` path in `targets/ecpix5.py` with pipelined `WishboneBurstToLiteDRAM` + unified `attach_ternary_accel()` helper; verify `≥ 70%` bus utilization under 20-cycle DRAM latency + wait-states in Verilator; add generic Linux `/dev/mem` (`DevMemBackend`) + U-Boot `bridge_enable_handoff` / `mem=512M` bring-up contract
    - [x] `7.3d` Pre-silicon DE10-Nano HPS bridge, physical DDR offset & Quartus bitstream closure (`setun/soc/bridges.py`, `targets/de10nano.py`, `scripts/fpga_build.py`): add `base_word_offset = 0x0800_0000` to `WishboneBurstToAvalonMM` mapping SoC `0x4000_0000..0x5FFF_FFFF` to reserved physical DDR `0x2000_0000..0x3FFF_FFFF`; add `AvalonMMSlaveToWishboneMaster` exposing `SetunDE10NanoSoC` CSRs to HPS `lwhps2fpga` (`0xFF20_0000`); add scripted `setun_cyclonev_hps.qsys` + Quartus `.sof`/compressed-`.rbf`/STA flow alongside CI Yosys mode
    - [x] `7.3b` Silicon (`board`): Measure sustained DDR streaming utilization `≥ 70%` on physical DE10-Nano (`92.67%` / `370.67 MB/s`)
  - [x] `7.4` Live terminal text generation (`setun run --prompt --tokenizer`, 5 prompts × 64 greedy tokens bit-exact vs. `1.5b` golden)
    - [x] `7.4a` Pre-board (`ref` CLI / `AccelDriver`): `320/320` greedy tokens & streamed text verified bit-exact across all 5 canonical prompts (`45.56M` cycles/step = `~2.2 tok/s` projected at `100 MHz` `R=4, L=64`)
    - [x] `7.4b` Silicon (`board`): Verified `320/320` greedy tokens + UTF-8 CLI streaming bit-exact on physical DE10-Nano (`104.60 MHz` STA bitstream, `91.57%` bus util)
  - [x] `7.5` & `7.6` Silicon 1-hour stability soak (`3703s`, `1,920` tokens, `354.30 GB` DDR3, `0` errors), hardware perplexity parity (`34.9998`), and roofline report (`docs/results.md`)
- **Track B — Full Decoder on Chip with Command Sequencer (Gate 4):** `4.1`–`4.8`, `4.10`, `4.11`.
- **Track C — Hardware Command-Schedule Emitter `setun pack-schedule | inspect` (Gate 5):** Lower `.ttape` layer graphs into static DMA/command-sequencer descriptor tables (`5.1`–`5.8`; strictly hardware descriptor packing, not a general host compiler).
- **Track D — Minimal Board Driver & Hardware CLI (`setun run | bench`):** Thin UART/DMA/Etherbone/`devmem` driver in `setun/runtime/`, `--schedule` fast-path execution in `setun run`, and cycle/throughput/power measurement harness (`8.1`, `8.3`; zero HTTP/serving stack):
  - [x] `8.1` Stateful runtime sessions, KV continuation & launch schedules (`setun/runtime/`, `setun run`)
    - [x] `8.1a` Stateful `M1Session` (`open_m1_session`), KV cache `reset(keep_prefix)` / `continue_turn()`, incremental token & UTF-8 text streaming (`stream_tokens`, `stream_text`), and deterministic `argmax_sample` — bit-exact vs single-pass golden model on identical multi-turn token history (`ref` & `sim`)
    - [x] `8.1b` Precompiled DDR launch schedule (`M1LaunchSchedule`, `setun run --schedule`) & multi-turn `--turn` CLI execution eliminating per-step descriptor recomputation
    - [x] `8.1c` Zero-parse `mmap` edge ABI exporter (`.sched.bin`, `.weights.bin`, `setun_abi.h`) packing little-endian tile descriptors, non-ternary host tensors (`embed_tokens`, `RMSNorm`/`SubLN`, `lm_head`, BPE vocab), and FNV-1a-64 stamps for external native runners (e.g. `veriObjC` in a separate repo)
  - [x] `8.2` *(Removed per Boundary Invariant)* — HTTP/OpenAI model servers excluded by design; `setun` ships strictly the hardware runtime library and `setun run | bench` CLIs
  - [ ] `8.3` Reproducible benchmark harness (`setun bench`)
    - [x] `8.3a` Pre-board (`ref` & Verilator `sim`): Single-command `setun bench` reporting decode `tok/s`, prefill `tok/s`, TTFT, optional `J/tok` (`--power-watts`), token NLL `perplexity` vs reference runtime, and deterministic `config_hash` (`hwconfig + model + git_commit`) in JSON & Markdown
    - [ ] `8.3b` Silicon (`board`): Re-verify single-command `setun bench --backend board` with measured rail/wall power (`--power-watts`) once DE10-Nano arrives (`docs/results.md`)
- **Track E — Prefill & GEMM Batching (`4.9`, `8.4`):**
  - [x] `4.9` Batched tile prefill baseline (`forward_m1_prefill`, `HybridM1Runner.prefill_tokens`, `HybridM0Runner.prefill_tokens`): 64-token prompt leaves KV cache & final hidden state `0`-ULP bit-identical to golden (`ref` & Verilator `sim`)
  - [x] `8.4` Batched stripe-replay GEMM prefill (`cfg.batch_m1`, `B = 1..16`, `setun bench --prefill-batch-size 16`): `>= 4x` faster 512-token TTFT vs token-by-token

---

## Gate 8 (`v0.1` Release): Two-Stage Holiday Launch Checklist

### Stage 1 — Soft Launch (`v0.1.0-rc1` · Insider Preview, No Board Needed)
- [ ] `8.5a` **`README.md` & ADR Index Sync:** Promote `M0`/`M1` silicon summary table from `docs/results.md`, update the legacy `20.99 MHz` OOC note to routed `104.60 MHz` (DE10-Nano) / `105.53 MHz` (ECPIX-5) `0-DSP` figures, and bump ADR range to `ADR-001..017`.
- [x] `8.5b` **Clean-Checkout 30-Min Smoke Gate (`367 s` measured):** Fresh `git clone --recurse-submodules` into a clean venv; run `pip install -e ".[dev]"`, `make doctor`, `setun run models/m0_toy.ttape --backend ref|sim --tokens 16`, and `setun diff` verbatim from `README.md`.
- [x] `8.6a` **Tag `v0.1.0-rc1` Pre-Release (`7200c4c`):** Attach `setun_de10nano.rbf` (`ffef0de9...`), `build/fpga/de10nano/csr.json`, `setun_ecpix5.bit`, and `reports/*.{json,md}` to GitHub pre-release.
- [ ] `6.8a` **LiteX Community Preview:** Share technical note on LiteX Discord / mailing list for clean-clone and `attach_ternary_accel()` BYO-board feedback.

### Stage 2 — Official Launch (`v0.1.0` · Untethered Public Hardware Showcase)
- [ ] `8.1c-demo` **Untethered Cortex-A9 C99 Execution (`~1.8–2.0 tok/s` Live Wall-Clock):** Run `setun export-edge` (`.sched.bin`, `.weights.bin`, `setun_abi.h`) and wire `/dev/mem` C99 + ARMv7 NEON inference in `ttape-runner` on DE10-Nano with no PC attached.
- [ ] `8.3b` **Inline Power Stamp (`J/tok`):** Measure DE10-Nano load watts and run `setun bench --backend board --power-watts <W>` to populate `hw_joules_per_token` in `reports/bench_m1_de10nano.{json,md}` and `docs/results.md`.
- [ ] `6.8b` **Showcase Media Assets:** Add DE10-Nano desk photo + 15–20s live terminal clip (`~2 tok/s`, `0` DSPs, `91.57%` bus util) to `README.md` and `docs/results.md`.
- [ ] `8.6b` **Tag `v0.1.0` Official Release & Publish (`Gate 8`):** Fold in `rc1` feedback, tag `v0.1.0`, and post showcase to `r/FPGA` and `Show HN`.
