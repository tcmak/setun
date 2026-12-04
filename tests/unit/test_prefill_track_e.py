"""Track E Part 2 tests: `4.9` 64-token 0-ULP KV/hidden parity & `8.4` 512-token >= 4x TTFT."""

from __future__ import annotations

import json
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts.hf_bitnet_to_ttape import convert_hf_dir_to_ttape
from setun import cli
from setun.ref.format import pack_ternary_tensor
from setun.ref.m0 import KVCache, build_toy_m0_model
from setun.ref.m1 import (
    M1Config,
    M1KVCache,
    M1LayerWeights,
    M1Model,
    build_rope_cache,
    forward_m1_prefill,
    forward_m1_token,
    load_m1_model,
)
from setun.runtime.bench import run_benchmark
from setun.runtime.m0_runner import HybridM0Runner, open_m0_backend
from setun.runtime.m1_runner import HybridM1Runner, open_m1_backend
from setun.runtime.session import M1Session
from tests.unit.test_hf_bitnet_to_ttape import _make_synthetic_bitnet_dir


def _build_synthetic_m1(
    *,
    d_model: int = 128,
    ffn_dim: int = 256,
    n_layers: int = 2,
    lanes: int = 64,
    group_size: int = 64,
    max_seq_len: int = 528,
) -> M1Model:
    rng = np.random.default_rng(1958)
    cfg = M1Config(
        model_type="bitnet_b1_58",
        vocab_size=64,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=4,
        n_kv_heads=2,
        head_dim=d_model // 4,
        ffn_dim=ffn_dim,
        max_seq_len=max_seq_len,
        group_size=group_size,
        lanes=lanes,
        rms_eps=1e-5,
        rope_theta=10000.0,
        hidden_act="relu2",
        tie_word_embeddings=True,
        scale_mode="per_tensor",
    )

    def _pack(nr: int, nc: int):
        w = rng.choice([-1, 0, 1], size=(nr, nc)).astype(np.int8)
        s = np.full((nr, nc // group_size), 256, dtype=np.uint16)
        return pack_ternary_tensor(w, s, group_size=group_size, shift=8)

    layers = []
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    for _ in range(n_layers):
        layers.append(
            M1LayerWeights(
                attn_norm=rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32),
                ffn_norm=rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32),
                q_proj=_pack(d_model, d_model),
                k_proj=_pack(kv_dim, d_model),
                v_proj=_pack(kv_dim, d_model),
                o_proj=_pack(d_model, d_model),
                gate_proj=_pack(ffn_dim, d_model),
                up_proj=_pack(ffn_dim, d_model),
                down_proj=_pack(d_model, ffn_dim),
                proj_scales={
                    k: 0.02
                    for k in (
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    )
                },
                q_norm=rng.uniform(0.8, 1.2, size=(cfg.head_dim,)).astype(np.float32),
                k_norm=rng.uniform(0.8, 1.2, size=(cfg.head_dim,)).astype(np.float32),
                attn_sub_norm=rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32),
                ffn_sub_norm=rng.uniform(0.8, 1.2, size=(ffn_dim,)).astype(np.float32),
            )
        )
    cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
    emb = rng.normal(0.0, 0.1, size=(cfg.vocab_size, d_model)).astype(np.float32)
    emb[0] = 0.0
    return M1Model(
        config=cfg,
        tok_embeddings=emb,
        layers=tuple(layers),
        final_norm=rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32),
        lm_head=None,
        rope_cos=cos,
        rope_sin=sin,
    )


def test_m1_64_token_prefill_kv_and_hidden_exact_4_9() -> None:
    model = _build_synthetic_m1(max_seq_len=96)
    rng = np.random.default_rng(64)
    prompt_64 = [0, *rng.integers(1, model.config.vocab_size, size=63).tolist()]

    kv_gold = M1KVCache.empty(model.config)
    gold_logits_all = []
    gold_hidden = np.empty(0, dtype=np.float32)
    for pos, tid in enumerate(prompt_64):
        lg, gold_hidden = forward_m1_token(model, tid, pos, kv_gold, mode="integer")
        gold_logits_all.append(lg)
    gold_logits_2d = np.stack(gold_logits_all, axis=0)

    kv_pf_ref = M1KVCache.empty(model.config)
    pf_lg, pf_hid = forward_m1_prefill(
        model, prompt_64, 0, kv_pf_ref, mode="integer", batch_size=16
    )
    # Second call hits cached ("gemm", layer_idx, proj_name) unpack entry
    kv_pf_ref2 = M1KVCache.empty(model.config)
    pf_lg2, _ = forward_m1_prefill(model, [0, 0], 0, kv_pf_ref2, mode="integer", batch_size=2)
    assert pf_lg2.shape == (model.config.vocab_size,)
    assert np.array_equal(kv_pf_ref.k_cache, kv_gold.k_cache)
    assert np.array_equal(kv_pf_ref.v_cache, kv_gold.v_cache)
    assert np.array_equal(pf_hid, gold_hidden)
    assert np.array_equal(pf_lg, gold_logits_2d[-1])

    kv_fp = M1KVCache.empty(model.config)
    lg_fp, _ = forward_m1_prefill(model, prompt_64[:4], 0, kv_fp, mode="fp32", batch_size=4)
    assert lg_fp.shape == (model.config.vocab_size,)

    with pytest.raises(ValueError, match="mode must be"):
        forward_m1_prefill(model, [1], 0, kv_fp, mode="bad")
    with pytest.raises(ValueError, match="non-empty"):
        forward_m1_prefill(model, [], 0, kv_fp)
    with pytest.raises(ValueError, match="batch_size must be >= 1"):
        forward_m1_prefill(model, [1], 0, kv_fp, batch_size=0)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        forward_m1_prefill(model, [1, 2], 95, kv_fp)
    with pytest.raises(ValueError, match="out of"):
        forward_m1_prefill(model, [999], 0, kv_fp)

    with open_m1_backend(model, "ref") as drv:
        runner = HybridM1Runner(model, drv, hw_max_rows=64)
        # Exercise unscheduled _gemm_hw with odd tail sub-batch (size 17 -> 16 + 1)
        kv_unsched = M1KVCache.empty(model.config)
        unsched_lg, _ = runner.prefill_tokens(prompt_64[:17], start_pos=0, kv_cache=kv_unsched)
        assert np.array_equal(unsched_lg, gold_logits_2d[16])

        # Exercise scheduled _gemm_hw across full 64-token prompt
        runner.schedule = runner.compile_schedule()
        kv_hw = M1KVCache.empty(model.config)
        hw_lg_2d, hw_hid = runner.prefill_tokens(
            prompt_64, start_pos=0, kv_cache=kv_hw, batch_size=16, return_all_logits=True
        )
        assert np.array_equal(kv_hw.k_cache, kv_gold.k_cache)
        assert np.array_equal(kv_hw.v_cache, kv_gold.v_cache)
        assert np.array_equal(hw_hid, gold_hidden)
        assert np.array_equal(hw_lg_2d, gold_logits_2d)

        kv_b1 = M1KVCache.empty(model.config)
        b1_lg, _ = runner.prefill_tokens(
            prompt_64[:3], start_pos=0, kv_cache=kv_b1, batch_size=1, return_all_logits=True
        )
        assert np.array_equal(b1_lg, gold_logits_2d[:3])
        with pytest.raises(ValueError, match="non-empty"):
            runner.prefill_tokens([], start_pos=0, kv_cache=kv_b1)

        sess_batch = M1Session(runner, prefill_batch_size=16)
        sess_single = M1Session(runner, prefill_batch_size=1)
        r_b = sess_batch.continue_turn(prompt_64, max_new_tokens=4)
        r_s = sess_single.continue_turn(prompt_64, max_new_tokens=4)
        assert r_b.generated_tokens == r_s.generated_tokens
        assert r_b.cycles < r_s.cycles


def test_m0_64_token_prefill_ref_fast_4_9(tmp_path: Path) -> None:
    base_toy = build_toy_m0_model()
    toy = replace(
        base_toy, config=replace(base_toy.config, max_seq_len=max(base_toy.config.max_seq_len, 72))
    )
    emb = toy.tok_embeddings.copy()
    emb[0] = 0.0
    toy = replace(toy, tok_embeddings=emb)

    rng = np.random.default_rng(409)
    prompt_64 = [0, *rng.integers(1, toy.config.vocab_size, size=63).tolist()]

    with open_m0_backend(toy, "ref") as drv:
        r_gold = HybridM0Runner(toy, drv)
        kv_gold = KVCache.empty(toy.config)
        gold_all = []
        gold_hid = np.empty(0, dtype=np.float32)
        for pos, tid in enumerate(prompt_64):
            lg, gold_hid = r_gold.forward_token(tid, pos=pos, kv_cache=kv_gold)
            gold_all.append(lg)

        r_pf = HybridM0Runner(toy, drv)
        kv_pf = KVCache.empty(toy.config)
        pf_lg, pf_hid = r_pf.prefill_tokens(prompt_64, start_pos=0, kv_cache=kv_pf, batch_size=16)
        for l_idx in range(len(toy.layers)):
            assert np.array_equal(kv_pf.k[l_idx], kv_gold.k[l_idx])
            assert np.array_equal(kv_pf.v[l_idx], kv_gold.v[l_idx])
        assert np.array_equal(pf_hid, gold_hid)
        assert np.array_equal(pf_lg, gold_all[-1])

        # Odd tail sub-batch (size 9 -> 8 + 1 on M0 ffn_dim), zero-act batch, and error checks
        kv_z = KVCache.empty(toy.config)
        r_pf.prefill_tokens([0, 0], start_pos=0, kv_cache=kv_z, batch_size=4)
        kv_odd = KVCache.empty(toy.config)
        odd_all, _ = r_pf.prefill_tokens(
            prompt_64[:9], start_pos=0, kv_cache=kv_odd, batch_size=9, return_all_logits=True
        )
        assert np.array_equal(odd_all, np.stack(gold_all[:9], axis=0))

        kv_b1 = KVCache.empty(toy.config)
        b1_all, _ = r_pf.prefill_tokens(
            prompt_64[:2], start_pos=0, kv_cache=kv_b1, batch_size=1, return_all_logits=True
        )
        assert np.array_equal(b1_all, np.stack(gold_all[:2], axis=0))

        with pytest.raises(ValueError, match="non-empty"):
            r_pf.prefill_tokens([], start_pos=0, kv_cache=kv_b1)
        with pytest.raises(ValueError, match="out of range"):
            r_pf.prefill_tokens([9999], start_pos=0, kv_cache=kv_b1)

    m0_ttape = Path("models/m0_toy.ttape")
    rb1 = run_benchmark(m0_ttape, backend="ref", prompt_tokens=[1, 2, 3, 4], prefill_batch_size=1)
    rb8 = run_benchmark(m0_ttape, backend="ref", prompt_tokens=[1, 2, 3, 4], prefill_batch_size=8)
    assert rb8.generated_tokens == rb1.generated_tokens


def _build_512_m1_ttape(tmp_path: Path, *, tie_embeddings: bool = True) -> Path:
    hf_dir = _make_synthetic_bitnet_dir(
        tmp_path / "hf_m1", vocab_size=64, tie_embeddings=tie_embeddings
    )
    ttape_path = tmp_path / "m1_test.ttape"
    convert_hf_dir_to_ttape(hf_dir, ttape_path, group_size=64, scale_mode="per_tensor")
    return ttape_path


def _build_512_m1_ttape(tmp_path: Path) -> Path:
    probe_dir = _make_synthetic_bitnet_dir(
        tmp_path / "hf_probe", vocab_size=80, tie_embeddings=True
    )
    cfg = json.loads((probe_dir / "config.json").read_text("utf-8"))
    old_h = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    head_dim = int(cfg.get("head_dim", old_h // n_heads))
    scale_f = max(1, 256 // old_h)

    cfg["hidden_size"] = old_h * scale_f
    cfg["intermediate_size"] = int(cfg["intermediate_size"]) * scale_f
    cfg["num_attention_heads"] = n_heads * scale_f
    if "num_key_value_heads" in cfg:
        cfg["num_key_value_heads"] = int(cfg["num_key_value_heads"]) * scale_f
    cfg["max_position_embeddings"] = 528
    if "num_hidden_layers" in cfg:
        cfg["num_hidden_layers"] = 1

    raw_st = (probe_dir / "model.safetensors").read_bytes()
    (hdr_len,) = struct.unpack_from("<Q", raw_st, 0)
    st_hdr = json.loads(raw_st[8 : 8 + hdr_len].decode("utf-8"))

    rng = np.random.default_rng(804)
    new_hdr: dict[str, object] = {}
    if "__metadata__" in st_hdr:
        new_hdr["__metadata__"] = st_hdr["__metadata__"]
    payload = bytearray()

    for name, meta in st_hdr.items():
        if name == "__metadata__" or ".layers.1." in name:
            continue
        dt = meta["dtype"]
        old_shape = list(meta["shape"])
        new_shape = [d if (d == 80 or d == head_dim or d == 1) else d * scale_f for d in old_shape]
        if len(new_shape) == 1:
            arr_f32 = np.ones(new_shape, dtype="<f4")
        elif "embed" in name or "lm_head" in name:
            arr_f32 = rng.normal(0.0, 0.08, size=new_shape).astype("<f4")
        else:
            arr_f32 = rng.choice([-1.0, 0.0, 1.0], size=new_shape).astype("<f4")

        if dt == "F32":
            tb = arr_f32.tobytes()
        elif dt == "F16":
            tb = arr_f32.astype("<f2").tobytes()
        elif dt == "BF16":
            tb = (arr_f32.view("<u4") >> 16).astype("<u2").tobytes()
        else:
            raise ValueError(f"Unsupported safetensors dtype {dt}")

        off0 = len(payload)
        payload.extend(tb)
        new_hdr[name] = {"dtype": dt, "shape": new_shape, "data_offsets": [off0, len(payload)]}

    hf_512 = tmp_path / "hf_512"
    hf_512.mkdir(parents=True, exist_ok=True)
    (hf_512 / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    hdr_bytes = json.dumps(new_hdr).encode("utf-8")
    if len(hdr_bytes) % 8 != 0:
        hdr_bytes += b" " * (8 - (len(hdr_bytes) % 8))
    (hf_512 / "model.safetensors").write_bytes(
        struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload)
    )

    out_ttape = tmp_path / "m1_512.ttape"
    convert_hf_dir_to_ttape(hf_512, out_ttape, group_size=64, scale_mode="per_tensor")
    return out_ttape


def test_m1_512_token_ttft_speedup_gate_8_4(tmp_path: Path) -> None:
    ttape = _build_512_m1_ttape(tmp_path)
    model = load_m1_model(ttape)

    rng = np.random.default_rng(512)
    prompt_512 = rng.integers(1, model.config.vocab_size, size=512).tolist()
    prompt_csv = ",".join(str(x) for x in prompt_512)

    out_b1 = tmp_path / "b1.json"
    out_b16 = tmp_path / "b16.json"
    assert (
        cli.main(
            [
                "bench",
                str(ttape),
                "--backend",
                "ref",
                "--prompt",
                prompt_csv,
                "--tokens",
                "2",
                "--prefill-batch-size",
                "1",
                "--json-out",
                str(out_b1),
            ]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "bench",
                str(ttape),
                "--backend",
                "ref",
                "--prompt",
                prompt_csv,
                "--tokens",
                "2",
                "--prefill-batch-size",
                "16",
                "--json-out",
                str(out_b16),
            ]
        )
        == 0
    )

    rec_b1 = json.loads(out_b1.read_text("utf-8"))
    rec_b16 = json.loads(out_b16.read_text("utf-8"))
    assert rec_b16["generated_tokens"] == rec_b1["generated_tokens"]
    assert rec_b16["hw_perplexity"] == rec_b1["hw_perplexity"]
    ttft_speedup = rec_b1["hw_ttft_ms"] / rec_b16["hw_ttft_ms"]
    assert ttft_speedup >= 4.0, f"Expected >= 4.0x 512-token TTFT speedup, got {ttft_speedup:.2f}x"

    with pytest.raises(ValueError, match="prefill_batch_size must be >= 1"):
        run_benchmark(ttape, backend="ref", prompt_tokens=[1, 2], prefill_batch_size=0)


@pytest.mark.slow
def test_m0_64_token_prefill_verilator_sim_4_9() -> None:
    base_toy = build_toy_m0_model()
    toy = replace(
        base_toy, config=replace(base_toy.config, max_seq_len=max(base_toy.config.max_seq_len, 72))
    )
    rng = np.random.default_rng(49)
    prompt_64 = rng.integers(1, toy.config.vocab_size, size=64).tolist()

    with open_m0_backend(toy, "ref") as drv_ref:
        r_gold = HybridM0Runner(toy, drv_ref)
        kv_gold = KVCache.empty(toy.config)
        gold_lg = np.empty(0, dtype=np.float32)
        gold_hid = np.empty(0, dtype=np.float32)
        for pos, tid in enumerate(prompt_64):
            gold_lg, gold_hid = r_gold.forward_token(tid, pos=pos, kv_cache=kv_gold)
        gold_cycles = r_gold.total_cycles

    with open_m0_backend(toy, "sim") as drv_sim:
        r_sim = HybridM0Runner(toy, drv_sim)
        kv_sim = KVCache.empty(toy.config)
        sim_lg, sim_hid = r_sim.prefill_tokens(
            prompt_64, start_pos=0, kv_cache=kv_sim, batch_size=16
        )

        for l_idx in range(len(toy.layers)):
            assert np.array_equal(kv_sim.k[l_idx], kv_gold.k[l_idx])
            assert np.array_equal(kv_sim.v[l_idx], kv_gold.v[l_idx])
        assert np.array_equal(sim_hid, gold_hid)
        assert np.array_equal(sim_lg, gold_lg)
        assert r_sim.total_cycles < gold_cycles // 2
