"""TDD unit tests for Task 1.2: bit-exact fast GEMV, zero-torch tokenizer & M1 baseline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.export_vectors import export_golden_vectors
from scripts.hf_bitnet_to_ttape import convert_hf_dir_to_ttape
from tests.unit.test_hf_bitnet_to_ttape import _make_synthetic_bitnet_dir


def _write_synthetic_tokenizer_json(path: Path, vocab_size: int = 96) -> Path:
    vocab: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2, "▁": 3}
    chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:-'/"
    for idx in range(4, vocab_size):
        ch = chars[(idx - 4) % len(chars)]
        tok = ch if idx < 4 + len(chars) else f"▁{ch}{idx}"
        vocab[tok] = idx
    tok_obj = {
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [],
        },
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": True},
            {"id": 1, "content": "<s>", "special": True},
            {"id": 2, "content": "</s>", "special": True},
        ],
    }
    path.write_text(json.dumps(tok_obj, indent=2), encoding="utf-8")
    return path


def test_tile_gemv_fast_is_bit_exact_vs_scalar_tile_gemv() -> None:
    """Verify vectorized int64 tile_gemv_fast matches scalar tile_gemv bit-for-bit."""
    from setun.ref.ops import tile_gemv, tile_gemv_fast

    rng = np.random.default_rng(2026)
    shapes = [
        (8, 128, 64, 64, 0),
        (7, 100, 64, 16, 5),
        (19, 300, 128, 64, 10),
        (5, 65, 64, 64, 30),
    ]
    for n_rows, k_cols, g_size, lanes, shift in shapes:
        w = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(n_rows, k_cols))
        x = rng.integers(-128, 128, size=(k_cols,), dtype=np.int8)
        x[0] = -128
        n_grp = (k_cols + g_size - 1) // g_size
        s = rng.integers(0, 2048, size=(n_rows, n_grp), dtype=np.uint16)

        ref = tile_gemv(w, x, s, group_size=g_size, lanes=lanes, rows=4, shift=shift)
        fast = tile_gemv_fast(w, x, s, group_size=g_size, lanes=lanes, rows=4, shift=shift)
        np.testing.assert_array_equal(fast, ref)


def test_zero_torch_tokenizer_and_m1_baseline_runner(tmp_path: Path) -> None:
    """Verify HFTokenizerLite, 5-prompt greedy ref_tokens.json, baselines.md, & make vectors."""
    from scripts.m1_baseline import (
        CANONICAL_PROMPTS,
        HFTokenizerLite,
        run_m1_baseline,
    )
    from scripts.m1_baseline import (
        main as base_main,
    )

    assert len(CANONICAL_PROMPTS) == 5

    hf_dir = _make_synthetic_bitnet_dir(tmp_path / "hf_m1", vocab_size=96, tie_embeddings=False)
    tok_path = _write_synthetic_tokenizer_json(hf_dir / "tokenizer.json", vocab_size=96)
    ttape_path = tmp_path / "m1.ttape"
    convert_hf_dir_to_ttape(hf_dir, ttape_path, group_size=64, scale_mode="per_tensor")

    tok = HFTokenizerLite.from_file(tok_path)
    ids = tok.encode("Hello Setun!", add_bos=True)
    assert ids[0] == 1 and len(ids) >= 6
    decoded = tok.decode(ids[1:])
    assert "Hello" in decoded and "Setun" in decoded

    vec_dir = tmp_path / "vectors"
    export_golden_vectors(vec_dir, preset="ci")
    ref_tok_path = vec_dir / "ref_tokens.json"
    md_path = tmp_path / "baselines.md"

    report = run_m1_baseline(
        ttape_path=ttape_path,
        tokenizer_path=tok_path,
        ref_tokens_out=ref_tok_path,
        baselines_md_out=md_path,
        repo_id="synthetic/bitnet-m1-test",
        max_new_tokens=8,
    )
    assert report["num_prompts"] == 5
    assert report["max_new_tokens"] == 8
    assert report["fp32_tok_per_s"] > 0.0 and report["integer_tok_per_s"] > 0.0
    assert ref_tok_path.exists() and md_path.exists()

    ref_data = json.loads(ref_tok_path.read_text("utf-8"))
    assert len(ref_data["prompts"]) == 5
    assert len(ref_data["prompts"][0]["fp32_new_tokens"]) == 8
    assert len(ref_data["prompts"][0]["integer_new_tokens"]) == 8

    md_txt = md_path.read_text("utf-8")
    assert report["git_commit"] in md_txt
    assert "synthetic/bitnet-m1-test" in md_txt

    # Re-running export_golden_vectors (make vectors) must NOT delete ref_tokens.json
    export_golden_vectors(vec_dir, preset="ci")
    assert ref_tok_path.exists()

    # CLI entrypoint smoke test
    rc = base_main(
        [
            "run-local",
            "--ttape",
            str(ttape_path),
            "--tokenizer",
            str(tok_path),
            "--ref-tokens-out",
            str(tmp_path / "cli_ref.json"),
            "--baselines-md-out",
            str(tmp_path / "cli_base.md"),
            "--max-new-tokens",
            "4",
        ]
    )
    assert rc == 0


def test_discover_hf_repo_files_and_unigram_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Unigram tokenizer.json support and HF API shard discovery."""
    import io
    import urllib.request

    from scripts.m1_baseline import HFTokenizerLite, discover_hf_repo_files

    uni_path = tmp_path / "unigram_tok.json"
    uni_obj = {
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [["<unk>", 0.0], ["<s>", 0.0], ["▁The", -1.0], ["▁cat", -1.5], ["a", -2.0]],
        },
        "added_tokens": [{"id": 1, "content": "<s>", "special": True}],
    }
    uni_path.write_text(json.dumps(uni_obj), encoding="utf-8")
    utok = HFTokenizerLite.from_file(uni_path)
    u_ids = utok.encode("The cat", add_bos=True)
    assert u_ids == [1, 2, 3]
    assert utok.decode([2, 3]) == "The cat"

    api_payload = json.dumps(
        {
            "sha": "deadbeef1234",
            "siblings": [
                {"rfilename": "config.json"},
                {"rfilename": "tokenizer.json"},
                {"rfilename": "model-00001-of-00002.safetensors", "lfs": {"oid": "aa" * 32}},
                {"rfilename": "model-00002-of-00002.safetensors", "lfs": {"oid": "bb" * 32}},
                {"rfilename": "model.safetensors.index.json"},
            ],
        }
    ).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30.0: _FakeResp(api_payload))
    rev, files, sha_map = discover_hf_repo_files("1bitLLM/bitnet_b1_58-large")
    assert rev == "deadbeef1234"
    assert "model-00001-of-00002.safetensors" in files
    assert sha_map["model-00001-of-00002.safetensors"] == "aa" * 32


def test_tile_gemv_fast_guards_and_bpe_merges_and_fetch_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restore 100% ops.py coverage & test BPE merges, byte fallback, and fetch-and-run CLI."""
    from scripts.m1_baseline import HFTokenizerLite
    from scripts.m1_baseline import main as base_main
    from setun.ref.ops import tile_gemv_fast

    w = np.ones((4, 64), dtype=np.int8)
    x = np.ones(64, dtype=np.int8)
    s = np.ones((4, 1), dtype=np.uint16)

    with pytest.raises(ValueError, match="rows >= 1"):
        tile_gemv_fast(w, x, s, group_size=64, lanes=64, rows=0)
    with pytest.raises(ValueError, match="multiple"):
        tile_gemv_fast(w, x, s, group_size=64, lanes=15)
    with pytest.raises(ValueError, match="shift"):
        tile_gemv_fast(w, x, s, group_size=64, lanes=64, shift=31)
    with pytest.raises(ValueError, match="weight shape"):
        tile_gemv_fast(np.ones(64, dtype=np.int8), x, s, group_size=64, lanes=64)
    with pytest.raises(ValueError, match="activation mismatch"):
        tile_gemv_fast(w, np.ones(8, dtype=np.int8), s, group_size=64, lanes=64)
    with pytest.raises(ValueError, match="int8 range"):
        tile_gemv_fast(w, np.full(64, 200, dtype=np.int16), s, group_size=64, lanes=64)
    with pytest.raises(ValueError, match="group scales"):
        tile_gemv_fast(w, x, np.ones((2, 1), dtype=np.uint16), group_size=64, lanes=64)

    # BPE with both list & string merges + <0xXX> UTF-8 byte fallback
    bpe_path = tmp_path / "bpe_merges.json"
    bpe_obj = {
        "model": {
            "type": "BPE",
            "vocab": {
                "<unk>": 0,
                "<s>": 1,
                "Ġ": 2,
                "a": 3,
                "b": 4,
                "ab": 5,
                "aba": 6,
                "<0xF0>": 7,
            },
            "merges": [["a", "b"], "ab a"],
        },
        "added_tokens": [{"id": 1, "content": "<s>", "special": True}],
    }
    bpe_path.write_text(json.dumps(bpe_obj), encoding="utf-8")
    btok = HFTokenizerLite.from_file(bpe_path)
    assert btok.encode("aba 🚀", add_bos=False)[0] == 6

    # Unigram unknown fallback path
    uni_path = tmp_path / "uni_unk.json"
    uni_path.write_text(
        json.dumps({"model": {"type": "Unigram", "unk_id": 0, "vocab": [["<unk>", 0.0]]}}),
        encoding="utf-8",
    )
    utok = HFTokenizerLite.from_file(uni_path)
    assert utok.encode("xyz", add_bos=False) == [0, 0, 0]

    # Mocked fetch-and-run CLI flow
    hf_src = _make_synthetic_bitnet_dir(tmp_path / "work" / "hf", vocab_size=96)
    _write_synthetic_tokenizer_json(hf_src / "tokenizer.json", vocab_size=96)

    monkeypatch.setattr(
        "scripts.m1_baseline.discover_hf_repo_files",
        lambda repo_id: ("abc1234", ("config.json", "tokenizer.json", "model.safetensors"), {}),
    )
    monkeypatch.setattr(
        "scripts.m1_baseline.fetch_hf_checkpoint",
        lambda repo_id, out_dir, **kw: {"ok": True},
    )
    rc = base_main(
        [
            "fetch-and-run",
            "--work-dir",
            str(tmp_path / "work"),
            "--max-new-tokens",
            "2",
            "--ref-tokens-out",
            str(tmp_path / "r.json"),
            "--baselines-md-out",
            str(tmp_path / "b.md"),
        ]
    )
    assert rc == 0


def test_m1_spec_tie_embeddings_and_cached_unpack(tmp_path: Path) -> None:
    """Verify live M1 tie_embeddings=True spec, cached unpacks, & K=4096 bit-exactness."""
    from scripts.hf_bitnet_to_ttape import CANDIDATE_M1_SPECS
    from setun.ref.m1 import M1KVCache, forward_m1_token, load_m1_model
    from setun.ref.ops import tile_gemv, tile_gemv_fast

    assert CANDIDATE_M1_SPECS["1bitLLM/bitnet_b1_58-large"].tie_embeddings is True

    rng = np.random.default_rng(700)
    w = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(12, 4096))
    x = rng.integers(-128, 128, size=(4096,), dtype=np.int8)
    s_uni = np.ones((12, 32), dtype=np.uint16) * 7
    ref = tile_gemv(w, x, s_uni, group_size=128, lanes=64, rows=4, shift=3)
    fast = tile_gemv_fast(w, x, s_uni, group_size=128, lanes=64, rows=4, shift=3)
    np.testing.assert_array_equal(fast, ref)

    hf_dir = _make_synthetic_bitnet_dir(tmp_path / "c_hf", vocab_size=64, tie_embeddings=True)
    tt = tmp_path / "c.ttape"
    convert_hf_dir_to_ttape(hf_dir, tt, group_size=64, scale_mode="per_tensor")
    model = load_m1_model(tt)
    assert len(model.unpacked_cache) == 0
    kv = M1KVCache.empty(model.config)
    forward_m1_token(model, 1, 0, kv, mode="integer")
    assert len(model.unpacked_cache) == 14
    forward_m1_token(model, 2, 1, kv, mode="fp32")
    assert len(model.unpacked_cache) == 14
