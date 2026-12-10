# Setun Benchmark Report (`82f1999611dd096c`)

| Field | Value |
|---|---|
| `config_hash` | `82f1999611dd096c` |
| `hwconfig_hash` | `5cb867d5e789b745` |
| `model_hash` | `b6f5a13ce59a7294` (`arena=0x2ab5d301018f3ea8`) |
| `git_commit` | `96ad3f56bb83` |
| Backend / Clock | `board` @ `100.00 MHz` |
| Model | `m0-small` (`m0`, `2` layers) |
| Tokens (`prefill` / `decode`) | `2` / `64` |
| HW TTFT | `0.3959 ms` (wall: `230.40 ms`) |
| HW Prefill Throughput | `5051.6532 tok/s` (wall: `8.68 tok/s`) |
| HW Decode Throughput | `3422.9792 tok/s` (wall: `5.93 tok/s`) |
| Bus Utilization / BW | `75.50%` / `301.9834 MB/s` |
| Energy (`hw_joules/tok`) | `N/A (pass --power-watts)` |
| Perplexity (`hw` / `ref_int` / `ref_fp32`) | `100.5436` / `100.5436` / `100.5492` (`delta=-0.0056`) |
| Bit-Exact vs Integer Reference | `True` |
