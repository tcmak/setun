"""TDD unit tests for Tasks 1.1 & 7.1: scripts/hf_bitnet_to_ttape.py, ADR-006 & DDR budgets."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pytest


def _pack_safetensors(tensors: dict[str, tuple[str, list[int], bytes]]) -> bytes:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(body)]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body)


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    bf16 = (u32 >> 16).astype("<u2")
    return bf16.tobytes()


def _make_synthetic_bitnet_dir(
    out_dir: Path,
    *,
    vocab_size: int = 96,
    tie_embeddings: bool = False,
    sharded: bool = False,
    qwen_style: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    d_model = 64
    ffn_dim = 128
    n_heads = 4
    n_kv = 2 if qwen_style else 4
    head_dim = d_model // n_heads
    kv_dim = n_kv * head_dim

    cfg = {
        "architectures": ["Qwen3ForCausalLM" if qwen_style else "BitnetForCausalLM"],
        "model_type": "qwen3" if qwen_style else "bitnet",
        "hidden_size": d_model,
        "intermediate_size": ffn_dim,
        "num_hidden_layers": 2,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "vocab_size": vocab_size,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": tie_embeddings,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    emb = rng.standard_normal((vocab_size, d_model), dtype=np.float32) * 0.02
    tensors["model.embed_tokens.weight"] = ("BF16", [vocab_size, d_model], _f32_to_bf16_bytes(emb))
    norm_f = np.ones(d_model, dtype=np.float32)
    tensors["model.norm.weight"] = ("F32", [d_model], norm_f.tobytes())
    if not tie_embeddings:
        lm = rng.standard_normal((vocab_size, d_model), dtype=np.float32) * 0.02
        tensors["lm_head.weight"] = ("F16", [vocab_size, d_model], lm.astype("<f2").tobytes())

    for l_idx in range(2):
        p = f"model.layers.{l_idx}"
        tensors[f"{p}.input_layernorm.weight"] = ("F32", [d_model], norm_f.tobytes())
        tensors[f"{p}.post_attention_layernorm.weight"] = ("F32", [d_model], norm_f.tobytes())
        if qwen_style:
            qh = np.ones(head_dim, dtype=np.float32)
            tensors[f"{p}.self_attn.q_norm.weight"] = ("F32", [head_dim], qh.tobytes())
            tensors[f"{p}.self_attn.k_norm.weight"] = ("F32", [head_dim], qh.tobytes())
        else:
            tensors[f"{p}.self_attn.inner_attn_ln.weight"] = ("F32", [d_model], norm_f.tobytes())
            ffn_ln = np.ones(ffn_dim, dtype=np.float32)
            tensors[f"{p}.mlp.ffn_layernorm.weight"] = ("F32", [ffn_dim], ffn_ln.tobytes())

        proj_shapes = {
            f"{p}.self_attn.q_proj.weight": (d_model, d_model),
            f"{p}.self_attn.k_proj.weight": (kv_dim, d_model),
            f"{p}.self_attn.v_proj.weight": (kv_dim, d_model),
            f"{p}.self_attn.o_proj.weight": (d_model, d_model),
            f"{p}.mlp.gate_proj.weight": (ffn_dim, d_model),
            f"{p}.mlp.up_proj.weight": (ffn_dim, d_model),
            f"{p}.mlp.down_proj.weight": (d_model, ffn_dim),
        }
        for t_name, (rows, cols) in proj_shapes.items():
            trits = rng.choice(np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=(rows, cols))
            gamma = np.float32(0.0625)
            w = trits * gamma
            tensors[t_name] = ("BF16", [rows, cols], _f32_to_bf16_bytes(w))

    if not sharded:
        (out_dir / "model.safetensors").write_bytes(_pack_safetensors(tensors))
    else:
        keys = list(tensors.keys())
        mid = len(keys) // 2
        s1 = {k: tensors[k] for k in keys[:mid]}
        s2 = {k: tensors[k] for k in keys[mid:]}
        (out_dir / "model-00001-of-00002.safetensors").write_bytes(_pack_safetensors(s1))
        (out_dir / "model-00002-of-00002.safetensors").write_bytes(_pack_safetensors(s2))
        s1_name = "model-00001-of-00002.safetensors"
        s2_name = "model-00002-of-00002.safetensors"
        wmap = {k: (s1_name if k in s1 else s2_name) for k in keys}
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8"
        )
    return out_dir


def test_bitnet_and_qwen_safetensors_to_ttape_v1_determinism(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify extended & grouped TTAPE v1.0 conversion, >65k vocab sharding, and CLI."""
    from scripts.hf_bitnet_to_ttape import convert_hf_dir_to_ttape
    from scripts.hf_bitnet_to_ttape import main as conv_main
    from setun.ref.format import _audit_ttape, load_ttape_layers
    from setun.runtime.weight_loader import verify_ttape_container

    # 1. BitNet SubLN + untied lm_head -> extended & grouped TTAPE v1.0
    src_dir = _make_synthetic_bitnet_dir(
        tmp_path / "bitnet_src", vocab_size=96, tie_embeddings=False
    )
    out_ext = tmp_path / "m1_ext.ttape"
    out_ext2 = tmp_path / "m1_ext2.ttape"
    rep1 = convert_hf_dir_to_ttape(src_dir, out_ext, group_size=64, scale_mode="per_tensor")
    rep2 = convert_hf_dir_to_ttape(src_dir, out_ext2, group_size=64, scale_mode="per_tensor")
    assert out_ext.read_bytes() == out_ext2.read_bytes()
    assert rep1["ttape_sha256"] == rep2["ttape_sha256"]

    verify_ttape_container(out_ext)
    code, msg, _, _ = _audit_ttape(out_ext.read_bytes(), reader_profile="extended")
    assert code == "TTAPE_OK", msg
    layers = load_ttape_layers(out_ext.read_bytes(), reader_profile="extended")
    assert len(layers) == 14
    # Must contain all three trit states {-1, 0, +1}
    from setun.ref.format import unpack_ternary_tensor

    w0, _, _ = unpack_ternary_tensor(layers[0])
    assert set(np.unique(w0).tolist()) == {-1, 0, 1}

    # Pure hardware 'grouped' profile (no 0x0007 or host layer kinds) via CLI
    out_grp = tmp_path / "m1_grp.ttape"
    rc = conv_main(
        [
            "convert",
            "--hf-dir",
            str(src_dir),
            "--out",
            str(out_grp),
            "--group-size",
            "64",
            "--profile",
            "grouped",
        ]
    )
    assert rc == 0 and "m1_grp.ttape" in capsys.readouterr().out
    code_g, msg_g, _, _ = _audit_ttape(out_grp.read_bytes(), reader_profile="grouped")
    assert code_g == "TTAPE_OK", msg_g

    # 2. Sharded Qwen/Bonsai style + per-group scales + >65535 vocab sharding
    qwen_dir = _make_synthetic_bitnet_dir(
        tmp_path / "qwen_big_vocab",
        vocab_size=66000,
        tie_embeddings=True,
        sharded=True,
        qwen_style=True,
    )
    out_qwen = tmp_path / "qwen.ttape"
    rep_q = convert_hf_dir_to_ttape(qwen_dir, out_qwen, group_size=64, scale_mode="grouped")
    assert rep_q["vocab_size"] == 66000
    code_q, msg_q, _, _ = _audit_ttape(out_qwen.read_bytes(), reader_profile="extended")
    assert code_q == "TTAPE_OK", msg_q

    # 3. DDR budget guard (--max-ddr-mib)
    with pytest.raises(ValueError, match="exceeds max_ddr_mib"):
        convert_hf_dir_to_ttape(src_dir, tmp_path / "fail.ttape", group_size=64, max_ddr_mib=0.0001)


def test_hf_fetcher_sha256_verification_and_corruption_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HTTPS checkpoint asset download + SHA-256 verification and mismatch rejection."""
    from scripts.hf_bitnet_to_ttape import ChecksumVerificationError, fetch_hf_checkpoint

    cfg_bytes = b'{"model_type":"bitnet","hidden_size":64}'
    st_bytes = _pack_safetensors({"w": ("I8", [4], b"\x01\x00\xff\x01")})
    sha_cfg = hashlib.sha256(cfg_bytes).hexdigest()
    sha_st = hashlib.sha256(st_bytes).hexdigest()

    payloads = {
        "config.json": (cfg_bytes, sha_cfg),
        "model.safetensors": (st_bytes, sha_st),
    }

    class _FakeResp(io.BytesIO):
        def __init__(self, data: bytes, etag_sha: str) -> None:
            super().__init__(data)
            self.headers = {"X-Linked-ETag": f'"{etag_sha}"'}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    def _fake_urlopen(req, timeout=60.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        fname = url.rsplit("/", 1)[-1]
        data, etag = payloads[fname]
        return _FakeResp(data, etag)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    dest = tmp_path / "dl_ok"
    manifest = fetch_hf_checkpoint(
        "1bitLLM/bitnet_b1_58-large",
        dest,
        files=("config.json", "model.safetensors"),
        expected_sha256={"config.json": sha_cfg, "model.safetensors": sha_st},
    )
    assert manifest["files"]["model.safetensors"]["sha256"] == sha_st
    # Cached re-run succeeds without error
    fetch_hf_checkpoint(
        "1bitLLM/bitnet_b1_58-large",
        dest,
        files=("config.json", "model.safetensors"),
        expected_sha256={"config.json": sha_cfg, "model.safetensors": sha_st},
    )

    with pytest.raises(ChecksumVerificationError, match="SHA-256 mismatch"):
        fetch_hf_checkpoint(
            "1bitLLM/bitnet_b1_58-large",
            tmp_path / "dl_bad",
            files=("config.json",),
            expected_sha256={"config.json": "00" * 32},
        )


def test_ddr_memory_budgets_models_md_and_adr006_sync() -> None:
    """Verify Task 7.1 DDR3 budgets, docs/models.md parity, ADR-006, and submodule."""
    from scripts.hf_bitnet_to_ttape import (
        CANDIDATE_M1_SPECS,
        PRIMARY_M1_REPO_ID,
        compute_ddr_memory_budget,
        generate_models_markdown,
    )

    assert PRIMARY_M1_REPO_ID == "1bitLLM/bitnet_b1_58-large"

    b_primary = compute_ddr_memory_budget(CANDIDATE_M1_SPECS["1bitLLM/bitnet_b1_58-large"])
    assert b_primary["hybrid_ddr_mib"] < 512.0
    assert b_primary["full_ddr_mib"] < 512.0
    assert b_primary["fits_ecpix5_hybrid"] is True
    assert b_primary["fits_ecpix5_full"] is True

    b_bonsai = compute_ddr_memory_budget(CANDIDATE_M1_SPECS["prism-ml/Bonsai-1.7B"])
    assert b_bonsai["fits_ecpix5_hybrid"] is True
    assert b_bonsai["fits_ecpix5_full"] is False
    assert b_bonsai["fits_de10nano_hybrid"] is True

    b_2b = compute_ddr_memory_budget(CANDIDATE_M1_SPECS["microsoft/bitnet-b1.58-2B-4T"])
    assert b_2b["fits_ecpix5_hybrid"] is False
    assert b_2b["fits_de10nano_hybrid"] is True

    # docs/models.md must match programmatic output byte-for-byte (Task 1.1)
    committed_md = Path("docs/models.md").read_text(encoding="utf-8")
    assert committed_md == generate_models_markdown()

    # ADR-006 must be Accepted and cite 1bitLLM/bitnet_b1_58-large
    decisions = Path("docs/decisions.md").read_text(encoding="utf-8")
    assert "ADR-006:" in decisions and "1bitLLM/bitnet_b1_58-large" in decisions

    # Frozen third_party/TernaryTape submodule must remain completely clean
    sub_diff = subprocess.check_output(
        ["git", "status", "--porcelain", "third_party/TernaryTape"], text=True
    ).strip()
    assert sub_diff == ""


def test_safetensors_dtypes_zero_scales_and_cli_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover U8/invalid dtypes, zero-weight matrices, CLI subcommands, and validation guards."""
    from scripts.hf_bitnet_to_ttape import (
        convert_hf_dir_to_ttape,
        load_hf_safetensors_dir,
        quantize_bitlinear_matrix,
        read_safetensors_file,
    )
    from scripts.hf_bitnet_to_ttape import (
        main as conv_main,
    )

    st_u8 = tmp_path / "u8.safetensors"
    st_u8.write_bytes(_pack_safetensors({"x": ("U8", [4], b"\x01\x02\x03\x04")}))
    assert list(read_safetensors_file(st_u8)["x"]) == [1.0, 2.0, 3.0, 4.0]

    st_bad = tmp_path / "bad.safetensors"
    st_bad.write_bytes(_pack_safetensors({"x": ("F64", [1], b"\x00" * 8)}))
    with pytest.raises(ValueError, match="unsupported safetensors dtype"):
        read_safetensors_file(st_bad)

    short_st = tmp_path / "short.safetensors"
    short_st.write_bytes(b"123")
    with pytest.raises(ValueError, match="truncated safetensors"):
        read_safetensors_file(short_st)

    with pytest.raises(FileNotFoundError, match="expected model.safetensors"):
        load_hf_safetensors_dir(tmp_path)

    z = np.zeros((4, 64), dtype=np.float32)
    _, s_pt = quantize_bitlinear_matrix(z, group_size=64, scale_mode="per_tensor")
    _, s_gp = quantize_bitlinear_matrix(z, group_size=64, scale_mode="grouped")
    assert s_pt == 0.0 and s_gp == 0.0

    with pytest.raises(ValueError, match="group_size"):
        quantize_bitlinear_matrix(z, group_size=32)
    with pytest.raises(ValueError, match="Unsupported scale_mode"):
        quantize_bitlinear_matrix(z, group_size=64, scale_mode="invalid")
    with pytest.raises(ValueError, match="profile must be"):
        convert_hf_dir_to_ttape(tmp_path, tmp_path / "o.ttape", profile="bad")

    # CLI render-models-md & fetch subcommands
    md_tmp = tmp_path / "models.md"
    assert conv_main(["render-models-md", "--out", str(md_tmp)]) == 0
    assert md_tmp.exists()

    monkeypatch.setattr(
        "scripts.hf_bitnet_to_ttape.fetch_hf_checkpoint",
        lambda repo_id, out_dir, revision="main": {"repo_id": repo_id, "ok": True},
    )
    assert conv_main(["fetch", "--out-dir", str(tmp_path / "f")]) == 0
