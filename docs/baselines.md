# M1 CPU Reference Runtime Baseline (`docs/baselines.md` — Task `1.2`)

## 1. Environment & Provenance
- **Model (`ADR-006`):** `1bitLLM/bitnet_b1_58-large` (HF revision `85d047191dcb224f0e04f20d26110caaf8dc1a47`)
- **Setun Git Commit:** `c0a077a553d8da034aa23387ac6a22b1ecc4fbb2`
- **Host CPU:** `Intel(R) Core(TM) i5-8500T CPU @ 2.10GHz` (`Linux 6.18.58.1-microsoft-standard-WSL2`)
- **Reproduction Command:** `python3 -m scripts.m1_baseline fetch-and-run --repo-id 1bitLLM/bitnet_b1_58-large --max-new-tokens 64`

## 2. Measured Throughput & Memory (`5` Prompts x `64` Greedy Tokens = `320` Tokens)

| Execution Mode | Decode `tok/s` | Total Elapsed (`s`) | Peak Process RSS (`MiB`) | Greedy Token Match vs FP32 |
|---|---|---|---|---|
| **Reference FP32 BitLinear (`mode=fp32`)** | `0.99` | `324.55` | `1881.37` | `100.0%` (oracle) |
| **Setun Golden Integer (`mode=integer`)** | `1.05` | `304.53` | `1881.37` | `71.25%` |

## 3. Deterministic Greedy Output Summary (`tests/vectors/ref_tokens.json`)

- **Prompt 0:** `The balanced ternary computer Setun was built in 1958 and`
  - `fp32_new_tokens[:8]`: `[338, 1603, 297, 671, 9826, 29889, 739, 338]`
  - `integer_new_tokens[:8]`: `[338, 1603, 297, 671, 9826, 29889, 739, 338]`
- **Prompt 1:** `In digital hardware design, a lookup table implements`
  - `fp32_new_tokens[:8]`: `[263, 16280, 1591, 363, 263, 2183, 848, 3829]`
  - `integer_new_tokens[:8]`: `[263, 16280, 1591, 363, 263, 2183, 848, 3829]`
- **Prompt 2:** `To verify bit-exact matrix multiplication on an FPGA,`
  - `fp32_new_tokens[:8]`: `[278, 383, 29925, 12739, 1818, 367, 2221, 304]`
  - `integer_new_tokens[:8]`: `[278, 383, 29925, 12739, 1818, 367, 2221, 304]`
- **Prompt 3:** `Once upon a time in a small workshop near the river,`
  - `fp32_new_tokens[:8]`: `[263, 767, 471, 1985, 373, 263, 1904, 310]`
  - `integer_new_tokens[:8]`: `[263, 767, 471, 1985, 373, 263, 1904, 310]`
- **Prompt 4:** `1, 1, 2, 3, 5, 8, 13, 21,`
  - `fp32_new_tokens[:8]`: `[29871, 29906, 29941, 29892, 29871, 29906, 29945, 29892]`
  - `integer_new_tokens[:8]`: `[29871, 29906, 29941, 29892, 29871, 29906, 29945, 29892]`
