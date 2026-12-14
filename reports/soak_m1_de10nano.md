# Setun M1 1-Hour Silicon Stability Soak (`e7fa141746f5`)

| Metric | Value |
|---|---|
| Window (UTC) | `2026-12-14T21:01:23Z` -> `2026-12-14T22:04:22Z` |
| Continuous Soak Duration | `3703.4 s` (target `3600 s`) |
| Arena `FNV-1a-64` | `0xb7a9b7e587a28f1a` |
| Canonical Prompt Iterations (`64` tok each) | `30` (`1920` greedy tokens) |
| Hardware `GEMV` Launches | `325,440` (`2,400` forward steps) |
| Cumulative Physical DDR3 Traffic | `354.301 GB` (`88,575,344,640` 32-bit beats) |
| Sustained Bus Utilization / BW | `90.98%` / `363.92 MB/s` @ `100.00 MHz` |
| Token Mismatches / CSR Errors | `0` / `0` |
| Post-Soak Perplexity (`hw` / `ref_int` / `ref_fp32`) | `34.9998` / `34.9998` / `34.2542` |
| Result | **PASS (`0`-ULP Bit-Exact)** |
