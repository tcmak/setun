# Setun Benchmark Report (`54c2abc76c60e56f`)

| Field | Value |
|---|---|
| `config_hash` | `54c2abc76c60e56f` |
| `hwconfig_hash` | `5cb867d5e789b745` |
| `model_hash` | `bb2a0e6e6a20f231` (`arena=0xb7a9b7e587a28f1a`) |
| `git_commit` | `5a0e7ca26dfb` |
| Backend / Clock | `board` @ `100.00 MHz` |
| Model | `llama` (`m1_hf`, `24` layers) |
| Tokens (`prefill` / `decode`) | `9` / `8` |
| HW TTFT | `758.0308 ms` (wall: `89160.92 ms`) |
| HW Prefill Throughput | `11.8729 tok/s` (wall: `0.10 tok/s`) |
| HW Decode Throughput | `2.0101 tok/s` (wall: `0.09 tok/s`) |
| Bus Utilization / BW | `89.12%` / `356.4977 MB/s` |
| Energy (`hw_joules/tok`) | `N/A (pass --power-watts)` |
| Perplexity (`hw` / `ref_int` / `ref_fp32`) | `19.5144` / `19.5144` / `19.1094` (`delta=+0.4049`) |
| Bit-Exact vs Integer Reference | `True` |
