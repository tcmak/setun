# Task 7.1 Memory Budget — `1bitLLM/bitnet_b1_58-large`

## 1. Board DDR Arena Breakdown (Track A Hybrid Mode)

| Component | Exact Bytes | Size (MiB) | ECPIX-5 (`512.00 MiB`) | DE10-Nano (`1024.00 MiB`) |
|---|---:|---:|---:|---:|
| Packed 2-bit trits (`24` layers x 7 projs) | `169,869,312` | `162.00 MiB` | `31.64%` | `15.82%` |
| Group scales (`u16`, `G=128`) | `10,616,832` | `10.12 MiB` | `1.98%` | `0.99%` |
| 16-byte DMA alignment padding | `0` | `0.00 MiB` | `0.0000%` | `0.0000%` |
| Activation + output DMA scratch | `20,480` | `0.02 MiB` | `0.0038%` | `0.0019%` |
| **Total Track A Board DDR** | **`180,506,624`** | **`172.14 MiB`** | **`33.62%` (PASS)** | **`16.81%` (PASS)** |

*Host FP32 auxiliary tables (`tok_embeddings`, tied `lm_head`, norms, RoPE): `189.06 MiB` (`198,248,448` B) in host DRAM.*

## 2. Context-Length & KV-Cache Sweep (Track A Hybrid vs. Full On-Board KV)

| Context (`T`) | KV Dtype | KV Cache | Track A Board DDR | ECPIX-5 (`512.00 MiB`) Hybrid / On-Board KV | DE10-Nano (`1024.00 MiB`) Hybrid / On-Board KV |
|---:|---|---:|---:|---|---|
| `512` | `FP16` | `72.00 MiB` | `172.14 MiB` | PASS / PASS (`244.14 MiB`) | PASS / PASS (`244.14 MiB`) |
| `512` | `FP32` | `144.00 MiB` | `172.14 MiB` | PASS / PASS (`316.14 MiB`) | PASS / PASS (`316.14 MiB`) |
| `1024` | `FP16` | `144.00 MiB` | `172.14 MiB` | PASS / PASS (`316.14 MiB`) | PASS / PASS (`316.14 MiB`) |
| `1024` | `FP32` | `288.00 MiB` | `172.14 MiB` | PASS / PASS (`460.14 MiB`) | PASS / PASS (`460.14 MiB`) |
| `2048` | `FP16` | `288.00 MiB` | `172.14 MiB` | PASS / PASS (`460.14 MiB`) | PASS / PASS (`460.14 MiB`) |
| `2048` | `FP32` | `576.00 MiB` | `172.14 MiB` | PASS / HOST-KV (`748.14 MiB`) | PASS / PASS (`748.14 MiB`) |
