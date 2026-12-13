# Setun Benchmark Report (`8041ad02cb28d6d7`)

| Field | Value |
|---|---|
| `config_hash` | `8041ad02cb28d6d7` |
| `hwconfig_hash` | `5cb867d5e789b745` |
| `model_hash` | `bb2a0e6e6a20f231` (`arena=0xb7a9b7e587a28f1a`) |
| `git_commit` | `1e237cacb23b-dirty` |
| Backend / Clock | `board` @ `100.00 MHz` |
| Model | `llama` (`m1_hf`, `24` layers) |
| Tokens (`prefill` / `decode`) | `9` / `8` |
| HW TTFT | `755.1272 ms` (wall: `83047.73 ms`) |
| HW Prefill Throughput | `11.9185 tok/s` (wall: `0.11 tok/s`) |
| HW Decode Throughput | `2.0342 tok/s` (wall: `0.09 tok/s`) |
| Bus Utilization / BW | `90.06%` / `360.2489 MB/s` |
| Energy (`hw_joules/tok`) | `N/A (pass --power-watts)` |
| Perplexity (`hw` / `ref_int` / `ref_fp32`) | `19.5144` / `19.5144` / `19.1094` (`delta=+0.4049`) |
| Bit-Exact vs Integer Reference | `True` |
