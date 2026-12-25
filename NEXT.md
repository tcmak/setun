# Next Up — Two-Stage `v0.1` Holiday Launch Plan

- **Sealed Baseline (`Gate 6` & `Gate 7` PASSED):** DE10-Nano `4096x4096` `0-DSP` bitstream closed at `104.60 MHz` (`+0.440 ns` WNS, `9,580` ALMs, `81` M10K); `M1` `700M` verified `822/822` ops & `320/320` canonical tokens bit-exact (`2.01 tok/s` HW decode, `11.87 tok/s` HW prefill, `91.57%` bus util) + `3703.4 s` (`354.30 GB`) 1-hour DDR3 soak (`0` errors) + `docs/results.md`.

## Stage 1: Soft Launch (`v0.1.0-rc1` — Laptop/WSL2 Only, No Board Required)
1. [ ] **`8.5a` `README.md` Sync:** Promote `M0`/`M1` silicon table from `docs/results.md`, update legacy `20.99 MHz` OOC prose to `104.60 MHz` / `105.53 MHz` routed `0-DSP` figures, and update ADR range (`ADR-001..017`).
2. [x] **`8.5b` Clean-Clone Gate (`367 s` <= `30 min`):** Fresh `git clone --recurse-submodules` -> `pip install -e ".[dev]"` -> `make doctor` -> `setun run models/m0_toy.ttape --backend sim --tokens 16` + `setun diff`.
3. [ ] **`6.8a` LiteX Preview (`8.6a` `v0.1.0-rc1` tagged at `7200c4c`):** Upload `.rbf`, `.bit`, `csr.json`, and `reports/` to GitHub pre-release; share on LiteX Discord.

## Stage 2: Official Launch (`v0.1.0` — Standalone DE10-Nano Demo)
1. [ ] **`8.1c-demo` Untethered Cortex-A9 C99 Runner:** `setun export-edge` -> native `/dev/mem` C99 + NEON execution in `ttape-runner` (`~1.8–2.0 tok/s` live terminal wall-clock, no PC tethered).
2. [ ] **`8.3b` Power Meter Stamp:** Measure DE10-Nano watts and run `setun bench --backend board --power-watts <W>` to populate `J/tok`.
3. [ ] **`6.8b` & `8.6b` Media, `v0.1.0` Tag & Public Launch:** Add board photo + 15s terminal clip, tag `v0.1.0`, and post to `r/FPGA` and `Show HN`.
