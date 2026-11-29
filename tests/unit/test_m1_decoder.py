"""TDD unit tests for Track A Task 1.5b: Golden integer M1 decoder (setun/ref/m1.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.hf_bitnet_to_ttape import convert_hf_dir_to_ttape
from setun.ref.m0 import cosine_similarity
from setun.runtime.trace import TraceRecorder, diff_traces
from tests.unit.test_hf_bitnet_to_ttape import _make_synthetic_bitnet_dir


def test_m1_bitnet_subln_untied_and_relu2_parity(tmp_path: Path) -> None:
    """Verify BitNet SubLN + untied lm_head + ReLU^2 integer-vs-fp32 parity & STRC traces."""
    from setun.ref.m1 import M1KVCache, forward_m1_token, generate_m1_greedy, load_m1_model

    # 1. BitNet-700M style: MHA + SubLN + SwiGLU + untied lm_head
    src_dir = _make_synthetic_bitnet_dir(
        tmp_path / "bitnet_silu", vocab_size=96, tie_embeddings=False, qwen_style=False
    )
    ttape_path = tmp_path / "m1_silu.ttape"
    convert_hf_dir_to_ttape(src_dir, ttape_path, group_size=64, scale_mode="per_tensor")

    model = load_m1_model(ttape_path)
    assert model.config.tie_word_embeddings is False
    assert model.lm_head is not None and model.lm_head.shape == (96, 64)

    kv_int = M1KVCache.empty(model.config)
    kv_fp = M1KVCache.empty(model.config)
    rec1 = TraceRecorder()
    rec2 = TraceRecorder()
    kv_int2 = M1KVCache.empty(model.config)

    for pos, tok in enumerate((3, 17, 42)):
        logits_i, hid_i = forward_m1_token(model, tok, pos, kv_int, mode="integer", trace_hook=rec1)
        logits_i2, _ = forward_m1_token(model, tok, pos, kv_int2, mode="integer", trace_hook=rec2)
        logits_f, hid_f = forward_m1_token(model, tok, pos, kv_fp, mode="fp32")
        assert cosine_similarity(hid_i, hid_f) >= 0.999
        assert cosine_similarity(logits_i, logits_f) >= 0.999
        np.testing.assert_array_equal(logits_i, logits_i2)

    diff = diff_traces(rec1.entries, rec2.entries)
    assert diff.matched is True
    op_names = {e.op_name for e in rec1.entries}
    assert {"embed", "layer.0.attn_sub_norm", "layer.0.ffn_sub_norm", "logits"} <= op_names

    # Greedy generation must be deterministic across runs
    gen1 = generate_m1_greedy(model, [1, 5, 9], max_new_tokens=4, mode="integer")
    gen2 = generate_m1_greedy(model, [1, 5, 9], max_new_tokens=4, mode="integer")
    assert gen1 == gen2 and len(gen1) == 7

    # 2. BitNet-2B style: GQA + SubLN + ReLU^2 + Q15 RoPE tables
    relu_dir = _make_synthetic_bitnet_dir(
        tmp_path / "bitnet_relu2", vocab_size=80, tie_embeddings=True, qwen_style=False
    )
    cfg_p = relu_dir / "config.json"
    cfg_d = json.loads(cfg_p.read_text("utf-8"))
    cfg_d["hidden_act"] = "relu2"
    cfg_p.write_text(json.dumps(cfg_d), encoding="utf-8")
    relu_ttape = tmp_path / "m1_relu2.ttape"
    convert_hf_dir_to_ttape(relu_dir, relu_ttape, group_size=64, scale_mode="per_tensor")

    m_relu = load_m1_model(relu_ttape, rope_dtype="q15")
    li, hi = forward_m1_token(m_relu, 4, 0, M1KVCache.empty(m_relu.config), mode="integer")
    lf, hf = forward_m1_token(m_relu, 4, 0, M1KVCache.empty(m_relu.config), mode="fp32")
    assert cosine_similarity(hi, hf) >= 0.999 and cosine_similarity(li, lf) >= 0.999


def test_m1_qwen_gqa_qknorm_and_custom_gemv_hook(tmp_path: Path) -> None:
    """Verify Qwen3/Bonsai GQA + QK-norm + grouped scales + pluggable Task 7.2 gemv_fn."""
    from setun.ref.format import unpack_ternary_tensor
    from setun.ref.m1 import M1KVCache, forward_m1_token, load_m1_model
    from setun.ref.ops import tile_gemv

    q_dir = _make_synthetic_bitnet_dir(
        tmp_path / "qwen_src", vocab_size=120, tie_embeddings=True, qwen_style=True
    )
    q_ttape = tmp_path / "qwen_m1.ttape"
    convert_hf_dir_to_ttape(q_dir, q_ttape, group_size=64, scale_mode="grouped")

    model = load_m1_model(q_ttape.read_bytes())
    assert model.config.n_heads == 4 and model.config.n_kv_heads == 2
    assert model.layers[0].q_norm is not None and model.layers[0].k_norm is not None

    calls: list[tuple[int, str]] = []

    def _custom_gemv(layer_idx: int, proj_name: str, packed, x_q: np.ndarray) -> np.ndarray:
        calls.append((layer_idx, proj_name))
        w, s_u16, shift = unpack_ternary_tensor(packed)
        return tile_gemv(w, x_q, s_u16, group_size=packed.group_size, lanes=16, rows=4, shift=shift)

    li_ref, hi_ref = forward_m1_token(model, 11, 0, M1KVCache.empty(model.config), mode="integer")
    li_hook, hi_hook = forward_m1_token(
        model, 11, 0, M1KVCache.empty(model.config), mode="integer", gemv_fn=_custom_gemv
    )
    lf, hf = forward_m1_token(model, 11, 0, M1KVCache.empty(model.config), mode="fp32")

    assert len(calls) == 14  # 2 layers * 7 projections
    np.testing.assert_array_equal(li_ref, li_hook)
    np.testing.assert_array_equal(hi_ref, hi_hook)
    assert cosine_similarity(hi_ref, hf) >= 0.999


def test_m1_perplexity_and_top1_agreement_and_guards(tmp_path: Path) -> None:
    """Verify perplexity/top-1 evaluator (Task 1.5 gate) and fail-closed input validation."""
    from dataclasses import replace

    from setun.ref.m1 import (
        M1KVCache,
        evaluate_m1_perplexity_and_agreement,
        forward_m1_token,
        generate_m1_greedy,
        load_m1_model,
    )

    src_dir = _make_synthetic_bitnet_dir(tmp_path / "eval_src", vocab_size=64, tie_embeddings=True)
    ttape_path = tmp_path / "eval.ttape"
    convert_hf_dir_to_ttape(src_dir, ttape_path, group_size=64, scale_mode="per_tensor")
    model = load_m1_model(ttape_path)

    tokens = [2, 7, 15, 23, 31, 4, 9, 12, 18]
    metrics = evaluate_m1_perplexity_and_agreement(model, tokens)
    assert metrics["ppl_fp32"] > 1.0 and metrics["ppl_integer"] > 1.0
    assert abs(metrics["ppl_rel_delta_pct"]) <= 2.0
    assert metrics["top1_agreement"] >= 0.95

    # Validation guards
    with pytest.raises(ValueError, match="m1_hf"):
        load_m1_model(Path("models/m0_toy.ttape"))
    with pytest.raises(ValueError, match="token_id"):
        forward_m1_token(model, 999, 0, M1KVCache.empty(model.config))
    with pytest.raises(ValueError, match="max_seq_len"):
        forward_m1_token(model, 1, model.config.max_seq_len, M1KVCache.empty(model.config))
    with pytest.raises(ValueError, match="mode"):
        forward_m1_token(model, 1, 0, M1KVCache.empty(model.config), mode="bad")
    with pytest.raises(ValueError, match="non-empty"):
        generate_m1_greedy(model, [], max_new_tokens=1)
    with pytest.raises(ValueError, match="at least 2"):
        evaluate_m1_perplexity_and_agreement(model, [1])

    bad_act_model = replace(model, config=replace(model.config, hidden_act="gelu_unknown"))
    with pytest.raises(ValueError, match="hidden_act"):
        forward_m1_token(bad_act_model, 1, 0, M1KVCache.empty(bad_act_model.config))
