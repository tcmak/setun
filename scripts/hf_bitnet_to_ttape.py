"""Tasks 1.1 & 7.1: Standalone HF 1.58-bit -> frozen TTAPE v1.0 converter, fetcher & budget tool."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from setun.ref.format import (
    ARCH_LAYER_STRUCT,
    AUX_ROLE_EMBEDDING,
    AUX_ROLE_RMSNORM,
    FLAG_MANIFEST,
    FLAG_NON_CORE,
    FP32_AUX_REC_STRUCT,
    GROUP_SCALE_REC_STRUCT,
    HEADER_STRUCT,
    LAYER_GLU_MUX,
    LAYER_HOST_EMBEDDING,
    LAYER_RMSNORM_SHIFT,
    LAYER_TERNARY_DENSE,
    MAGIC,
    SECTION_HEADER_STRUCT,
    TAG_ARCH_DESCRIPTOR,
    TAG_FP32_AUX,
    TAG_GROUP_SCALES_U16,
    TAG_MANIFEST,
    TAG_SCALES,
    TAG_WEIGHTS,
    VALID_GROUP_SIZES,
    VERSION_MAJOR,
    VERSION_MINOR,
    PackedTernaryTensor,
    _clog2_u16,
    _fnv1a_32,
    _fnv1a_64,
    _header_fnv1a_32,
    pack_ternary_tensor,
    pack_trits_1d,
    unpack_ternary_tensor,
)
from setun.ref.m0 import PRESET_CONFIGS, load_m0_model

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_M0_TTAPE = REPO_ROOT / "models" / "m0_toy.ttape"
PRIMARY_M1_REPO_ID = "1bitLLM/bitnet_b1_58-large"
MAX_U16_DIM = 65535
GROUPED_MANTISSA_SHIFT = 10  # max scale_u16 = 1024 -> 64 * 16384 * 1024 = 2^30 < INT32_MAX


class ChecksumVerificationError(ValueError):
    """Raised when a downloaded Hugging Face checkpoint asset fails SHA-256 verification."""


@dataclass(frozen=True)
class HFModelSpec:
    """Canonical architectural metadata for M1 reference & compatibility-tier models."""

    repo_id: str
    role: str
    license_spdx: str
    source_url: str
    weight_encoding: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_dim: int
    vocab_size: int
    max_seq_len: int
    norm_type: str
    activation: str
    rope_theta: float
    tie_embeddings: bool


CANDIDATE_M1_SPECS: dict[str, HFModelSpec] = {
    "1bitLLM/bitnet_b1_58-large": HFModelSpec(
        repo_id="1bitLLM/bitnet_b1_58-large",
        role="Primary M1 Benchmark (ADR-006)",
        license_spdx="MIT",
        source_url="https://huggingface.co/1bitLLM/bitnet_b1_58-large",
        weight_encoding="1.58-bit ternary {-1, 0, +1}",
        n_layers=24,
        d_model=1536,
        n_heads=16,
        n_kv_heads=16,
        head_dim=96,
        ffn_dim=4096,
        vocab_size=32002,
        max_seq_len=2048,
        norm_type="RMSNorm + SubLN",
        activation="SwiGLU (SiLU)",
        rope_theta=10000.0,
        tie_embeddings=True,
    ),
    "tiiuae/Falcon-E-1B-Base": HFModelSpec(
        repo_id="tiiuae/Falcon-E-1B-Base",
        role="1B Native Ternary Tier",
        license_spdx="Apache-2.0",
        source_url="https://huggingface.co/tiiuae/Falcon-E-1B-Base",
        weight_encoding="1.58-bit ternary {-1, 0, +1}",
        n_layers=24,
        d_model=2048,
        n_heads=16,
        n_kv_heads=16,
        head_dim=128,
        ffn_dim=5632,
        vocab_size=32768,
        max_seq_len=2048,
        norm_type="RMSNorm + SubLN",
        activation="SwiGLU (SiLU)",
        rope_theta=10000.0,
        tie_embeddings=False,
    ),
    "prism-ml/Bonsai-1.7B": HFModelSpec(
        repo_id="prism-ml/Bonsai-1.7B",
        role="1.7B Qwen3 Hybrid Tier",
        license_spdx="Apache-2.0",
        source_url="https://huggingface.co/prism-ml/Bonsai-1.7B",
        weight_encoding="1-bit {-1, +1} (G=128 subset)",
        n_layers=28,
        d_model=2048,
        n_heads=16,
        n_kv_heads=8,
        head_dim=128,
        ffn_dim=6144,
        vocab_size=151936,
        max_seq_len=4096,
        norm_type="RMSNorm + QK-norm",
        activation="SwiGLU (SiLU)",
        rope_theta=1000000.0,
        tie_embeddings=True,
    ),
    "microsoft/bitnet-b1.58-2B-4T": HFModelSpec(
        repo_id="microsoft/bitnet-b1.58-2B-4T",
        role="2.4B 1-GiB Board Tier",
        license_spdx="MIT",
        source_url="https://huggingface.co/microsoft/bitnet-b1.58-2B-4T",
        weight_encoding="1.58-bit ternary {-1, 0, +1}",
        n_layers=30,
        d_model=2560,
        n_heads=20,
        n_kv_heads=5,
        head_dim=128,
        ffn_dim=6912,
        vocab_size=128256,
        max_seq_len=4096,
        norm_type="RMSNorm + SubLN",
        activation="ReLU^2 (Squared ReLU)",
        rope_theta=500000.0,
        tie_embeddings=True,
    ),
}


def compute_ddr_memory_budget(
    spec: HFModelSpec,
    *,
    group_size: int = 128,
    context_len: int = 1024,
) -> dict[str, float | int | bool]:
    """Compute exact Task 7.1 DDR3 footprint (MiB) for Hybrid (Track A) & Full (Track B) modes."""
    q_dim = spec.n_heads * spec.head_dim
    kv_dim = spec.n_kv_heads * spec.head_dim
    per_layer_trits = (
        q_dim * spec.d_model
        + 2 * (kv_dim * spec.d_model)
        + spec.d_model * q_dim
        + 2 * (spec.ffn_dim * spec.d_model)
        + spec.d_model * spec.ffn_dim
    )
    total_trits = spec.n_layers * per_layer_trits
    trit_bytes = total_trits // 4
    scale_bytes = (total_trits // group_size) * 2
    scratch_bytes = 2 * 1024 * 1024  # 2 MiB aligned DMA activation/output ping-pong buffers

    hybrid_bytes = trit_bytes + scale_bytes + scratch_bytes
    embed_tables = 1 if spec.tie_embeddings else 2
    embed_fp16_bytes = embed_tables * spec.vocab_size * spec.d_model * 2
    kv_fp16_bytes = spec.n_layers * 2 * context_len * kv_dim * 2
    full_bytes = hybrid_bytes + embed_fp16_bytes + kv_fp16_bytes

    mib = float(1024 * 1024)
    hybrid_mib = round(hybrid_bytes / mib, 2)
    full_mib = round(full_bytes / mib, 2)
    return {
        "total_trits": total_trits,
        "trit_mib": round(trit_bytes / mib, 2),
        "scale_mib": round(scale_bytes / mib, 2),
        "kv_cache_mib": round(kv_fp16_bytes / mib, 2),
        "embed_fp16_mib": round(embed_fp16_bytes / mib, 2),
        "scratch_mib": round(scratch_bytes / mib, 2),
        "hybrid_ddr_mib": hybrid_mib,
        "full_ddr_mib": full_mib,
        "fits_ecpix5_hybrid": hybrid_mib <= 512.0,
        "fits_ecpix5_full": full_mib <= 512.0,
        "fits_de10nano_hybrid": hybrid_mib <= 1024.0,
        "fits_de10nano_full": full_mib <= 1024.0,
    }


def _decode_safetensor_slice(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    elif dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        arr = (u16 << 16).view("<f4").astype(np.float32)
    elif dtype == "I8":
        arr = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    elif dtype == "U8":
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
    else:
        raise ValueError(f"[hf_bitnet_to_ttape] unsupported safetensors dtype {dtype!r}.")
    return arr.reshape(shape).copy()


def read_safetensors_file(path: Path) -> dict[str, np.ndarray]:
    """Zero-PyTorch reader for a single .safetensors file into float32 NumPy arrays."""
    blob = path.read_bytes()
    if len(blob) < 8:
        raise ValueError(f"[hf_bitnet_to_ttape] truncated safetensors file: {path}")
    (hdr_len,) = struct.unpack_from("<Q", blob, 0)
    hdr_end = 8 + hdr_len
    meta = json.loads(blob[8:hdr_end].decode("utf-8"))
    out: dict[str, np.ndarray] = {}
    for name, info in meta.items():
        if name == "__metadata__":
            continue
        s_off, e_off = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        raw = blob[hdr_end + s_off : hdr_end + e_off]
        out[name] = _decode_safetensor_slice(
            raw, str(info["dtype"]), [int(d) for d in info["shape"]]
        )
    return out


def load_hf_safetensors_dir(hf_dir: Path) -> dict[str, np.ndarray]:
    """Load either model.safetensors or sharded model.safetensors.index.json from `hf_dir`."""
    idx_path = hf_dir / "model.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        shards = sorted(set(idx["weight_map"].values()))
        merged: dict[str, np.ndarray] = {}
        for shard_name in shards:
            merged.update(read_safetensors_file(hf_dir / shard_name))
        return merged
    single = hf_dir / "model.safetensors"
    if single.exists():
        return read_safetensors_file(single)
    raise FileNotFoundError(
        "[hf_bitnet_to_ttape] expected model.safetensors or "
        f"model.safetensors.index.json in {hf_dir}."
    )


def quantize_bitlinear_matrix(
    weight_f32: np.ndarray,
    *,
    group_size: int = 128,
    scale_mode: str = "per_tensor",
) -> tuple[PackedTernaryTensor, float]:
    """Quantize unpacked 1.58-bit BitLinear weights into PackedTernaryTensor + scale."""
    if group_size not in VALID_GROUP_SIZES:
        raise ValueError(f"group_size must be in {VALID_GROUP_SIZES}, got {group_size}.")
    w = np.asarray(weight_f32, dtype=np.float32)
    n_rows, n_cols = w.shape
    n_groups = (n_cols + group_size - 1) // group_size
    k_pad = n_groups * group_size
    w_pad = np.zeros((n_rows, k_pad), dtype=np.float32)
    w_pad[:, :n_cols] = w

    if scale_mode == "per_tensor":
        gamma = float(np.mean(np.abs(w)))
        if gamma <= 1e-12:
            trits = np.zeros((n_rows, n_cols), dtype=np.int8)
            scales_u16 = np.zeros((n_rows, n_groups), dtype=np.uint16)
            return pack_ternary_tensor(trits, scales_u16, group_size=group_size, shift=0), 0.0
        trits = np.clip(np.rint(w / gamma), -1.0, 1.0).astype(np.int8)
        scales_u16 = np.ones((n_rows, n_groups), dtype=np.uint16)
        return pack_ternary_tensor(trits, scales_u16, group_size=group_size, shift=0), gamma

    if scale_mode == "grouped":
        w_grp = w_pad.reshape(n_rows, n_groups, group_size)
        g_scales = np.mean(np.abs(w_grp), axis=2)  # (N, n_groups)
        s_max = float(np.max(g_scales))
        if s_max <= 1e-12:
            trits = np.zeros((n_rows, n_cols), dtype=np.int8)
            scales_u16 = np.zeros((n_rows, n_groups), dtype=np.uint16)
            return pack_ternary_tensor(trits, scales_u16, group_size=group_size, shift=0), 0.0
        safe_g = np.maximum(g_scales[..., None], 1e-12)
        trits_pad = np.clip(np.rint(w_grp / safe_g), -1.0, 1.0).astype(np.int8)
        trits = trits_pad.reshape(n_rows, k_pad)[:, :n_cols]
        max_m = float(1 << GROUPED_MANTISSA_SHIFT)
        scales_u16 = np.clip(np.rint((g_scales / s_max) * max_m), 0.0, 65535.0).astype(np.uint16)
        unit_scale = s_max / max_m
        return (
            pack_ternary_tensor(
                trits, scales_u16, group_size=group_size, shift=GROUPED_MANTISSA_SHIFT
            ),
            unit_scale,
        )

    raise ValueError(f"Unsupported scale_mode {scale_mode!r}: expected 'per_tensor' or 'grouped'.")


def convert_hf_dir_to_ttape(
    hf_dir: Path | str,
    out_path: Path | str,
    *,
    group_size: int = 128,
    scale_mode: str = "per_tensor",
    profile: str = "extended",
    max_ddr_mib: float | None = None,
) -> dict[str, object]:
    """Pack a local HF BitNet/Falcon-E/Qwen3 directory into frozen TTAPE v1.0."""
    if profile not in ("extended", "grouped"):
        raise ValueError(f"profile must be 'extended' or 'grouped', got {profile!r}.")

    src = Path(hf_dir)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    tensors = load_hf_safetensors_dir(src)

    n_layers = int(cfg["num_hidden_layers"])
    d_model = int(cfg["hidden_size"])
    ffn_dim = int(cfg["intermediate_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim", d_model // n_heads))
    vocab_size = int(cfg["vocab_size"])
    max_seq = min(MAX_U16_DIM, int(cfg.get("max_position_embeddings", 2048)))
    tie_emb = bool(cfg.get("tie_word_embeddings", False))

    arch_entries: list[bytes] = []
    fp32_records: list[bytes] = []
    weight_chunks: list[bytes] = []
    scale_s16_list: list[int] = []
    group_records: list[bytes] = []
    proj_scales: dict[str, float] = {}
    aux_layout: list[dict[str, object]] = []

    def _add_fp32(name: str, role: int, arr: np.ndarray, l_idx: int) -> None:
        flat = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
        fp32_records.append(
            FP32_AUX_REC_STRUCT.pack(l_idx, role, 0, int(flat.size)) + flat.tobytes()
        )
        aux_layout.append({"name": name, "role": role, "shape": list(arr.shape)})

    def _add_rmsnorm(name: str, arr: np.ndarray) -> None:
        if profile != "extended":
            return
        l_idx = len(arch_entries)
        dim = int(arr.size)
        arch_entries.append(ARCH_LAYER_STRUCT.pack(LAYER_RMSNORM_SHIFT, dim, dim, 0, 0, 0, max_seq))
        _add_fp32(name, AUX_ROLE_RMSNORM, arr, l_idx)

    def _add_sharded_vocab_tensor(name: str, kind: int, role: int, mat: np.ndarray) -> None:
        if profile != "extended":
            return
        rows, cols = int(mat.shape[0]), int(mat.shape[1])
        for start in range(0, rows, MAX_U16_DIM):
            sub = mat[start : min(rows, start + MAX_U16_DIM)]
            r_sub = int(sub.shape[0])
            l_idx = len(arch_entries)
            dim_in, dim_out = r_sub, cols
            arch_entries.append(ARCH_LAYER_STRUCT.pack(kind, dim_in, dim_out, 0, 0, 0, max_seq))
            _add_fp32(f"{name}[{start}:{start + r_sub}]", role, sub, l_idx)

    def _add_dense(key: str, w_mat: np.ndarray) -> None:
        packed, u_scale = quantize_bitlinear_matrix(
            w_mat, group_size=group_size, scale_mode=scale_mode
        )
        proj_scales[key] = float(u_scale)
        l_idx = len(arch_entries)
        w_logical, scales_u16, shift = unpack_ternary_tensor(packed)
        n_rows, n_cols = w_logical.shape
        row_bytes = (n_cols + 3) // 4
        w_wire = np.pad(w_logical, ((0, 0), (0, row_bytes * 4 - n_cols)))
        weight_chunks.append(np.ascontiguousarray(pack_trits_1d(w_wire), dtype=np.uint8).tobytes())
        scale_s16_list.append(-shift)
        n_groups = int(scales_u16.shape[1])
        group_records.append(
            GROUP_SCALE_REC_STRUCT.pack(l_idx, packed.group_size, shift, 0, n_groups)
            + np.ascontiguousarray(scales_u16, dtype="<u2").tobytes()
        )
        red = _clog2_u16(n_cols)
        arch_entries.append(
            ARCH_LAYER_STRUCT.pack(LAYER_TERNARY_DENSE, n_cols, n_rows, red, 0, red, max_seq)
        )

    _add_sharded_vocab_tensor(
        "tok_embeddings",
        LAYER_HOST_EMBEDDING,
        AUX_ROLE_EMBEDDING,
        tensors["model.embed_tokens.weight"],
    )

    for b_idx in range(n_layers):
        p = f"model.layers.{b_idx}"
        _add_rmsnorm(f"layers.{b_idx}.attn_norm", tensors[f"{p}.input_layernorm.weight"])
        _add_dense(f"layers.{b_idx}.q_proj", tensors[f"{p}.self_attn.q_proj.weight"])
        _add_dense(f"layers.{b_idx}.k_proj", tensors[f"{p}.self_attn.k_proj.weight"])
        _add_dense(f"layers.{b_idx}.v_proj", tensors[f"{p}.self_attn.v_proj.weight"])

        if f"{p}.self_attn.q_norm.weight" in tensors:
            _add_rmsnorm(f"layers.{b_idx}.q_norm", tensors[f"{p}.self_attn.q_norm.weight"])
        if f"{p}.self_attn.k_norm.weight" in tensors:
            _add_rmsnorm(f"layers.{b_idx}.k_norm", tensors[f"{p}.self_attn.k_norm.weight"])
        for sub_attn_key in ("inner_attn_ln", "attn_sub_norm"):
            full_k = f"{p}.self_attn.{sub_attn_key}.weight"
            if full_k in tensors:
                _add_rmsnorm(f"layers.{b_idx}.attn_sub_norm", tensors[full_k])

        _add_dense(f"layers.{b_idx}.o_proj", tensors[f"{p}.self_attn.o_proj.weight"])
        _add_rmsnorm(f"layers.{b_idx}.ffn_norm", tensors[f"{p}.post_attention_layernorm.weight"])
        _add_dense(f"layers.{b_idx}.gate_proj", tensors[f"{p}.mlp.gate_proj.weight"])
        _add_dense(f"layers.{b_idx}.up_proj", tensors[f"{p}.mlp.up_proj.weight"])
        if profile == "extended":
            arch_entries.append(
                ARCH_LAYER_STRUCT.pack(LAYER_GLU_MUX, ffn_dim, ffn_dim, 0, 0, 0, max_seq)
            )
        for sub_ffn_key in ("ffn_layernorm", "ffn_sub_norm"):
            full_k = f"{p}.mlp.{sub_ffn_key}.weight"
            if full_k in tensors:
                _add_rmsnorm(f"layers.{b_idx}.ffn_sub_norm", tensors[full_k])
        _add_dense(f"layers.{b_idx}.down_proj", tensors[f"{p}.mlp.down_proj.weight"])

    _add_rmsnorm("final_norm", tensors["model.norm.weight"])
    if not tie_emb and "lm_head.weight" in tensors:
        _add_sharded_vocab_tensor(
            "lm_head",
            LAYER_HOST_EMBEDDING,
            AUX_ROLE_EMBEDDING,
            tensors["lm_head.weight"],
        )

    weights_payload = b"".join(weight_chunks)
    scales_payload = struct.pack(f"<{len(scale_s16_list)}h", *scale_s16_list)
    arch_payload = struct.pack("<HH", len(arch_entries), 0) + b"".join(arch_entries)
    group_payload = struct.pack("<HH", len(group_records), 0) + b"".join(group_records)

    hybrid_ddr_mib = (len(weights_payload) + len(group_payload)) / float(1024 * 1024)
    if max_ddr_mib is not None and hybrid_ddr_mib > max_ddr_mib:
        raise ValueError(
            f"[hf_bitnet_to_ttape] ternary arena ({hybrid_ddr_mib:.2f} MiB) exceeds "
            f"max_ddr_mib ({max_ddr_mib:.2f} MiB)."
        )

    fp32_payload = (
        struct.pack("<HH", len(fp32_records), 0) + b"".join(fp32_records)
        if profile == "extended"
        else b""
    )
    qp_json = json.dumps(
        {
            "arch": "m1_hf",
            "model_type": str(cfg.get("model_type", "bitnet")),
            "n_layers": n_layers,
            "d_model": d_model,
            "ffn_dim": ffn_dim,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab_size,
            "max_seq_len": int(cfg.get("max_position_embeddings", 2048)),
            "rms_eps": float(cfg.get("rms_norm_eps", 1e-5)),
            "rope_theta": float(cfg.get("rope_theta", 10000.0)),
            "hidden_act": str(cfg.get("hidden_act", "silu")),
            "tie_word_embeddings": tie_emb,
            "group_size": group_size,
            "scale_mode": scale_mode,
            "proj_scales": proj_scales,
            "aux_layout": aux_layout,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest_hex = (
        hashlib.sha256(weights_payload + group_payload + fp32_payload).hexdigest().encode("ascii")
    )
    run_id = hashlib.sha256(qp_json).hexdigest()[:32].encode("ascii")
    manifest_fields = (
        b"setun/hf-bitnet-ttape/1.0",
        run_id,
        f"b158-{scale_mode}-g{group_size}".encode("ascii"),
        qp_json,
        digest_hex,
    )
    manifest_payload = b"".join(struct.pack("<H", len(f)) + f for f in manifest_fields)

    sec_list: list[tuple[int, bytes]] = [
        (TAG_WEIGHTS, weights_payload),
        (TAG_SCALES, scales_payload),
        (TAG_ARCH_DESCRIPTOR, arch_payload),
        (TAG_MANIFEST, manifest_payload),
        (TAG_GROUP_SCALES_U16, group_payload),
    ]
    if profile == "extended":
        sec_list.append((TAG_FP32_AUX, fp32_payload))

    sec_blobs = bytearray()
    for tag, payload in sec_list:
        sec_blobs.extend(SECTION_HEADER_STRUCT.pack(tag, 0, len(payload), _fnv1a_32(payload)))
        sec_blobs.extend(payload)

    sec_bytes = bytes(sec_blobs)
    flags = FLAG_MANIFEST | FLAG_NON_CORE
    artifact_id = _fnv1a_64(sec_bytes)
    draft_hdr = HEADER_STRUCT.pack(
        MAGIC,
        VERSION_MAJOR,
        VERSION_MINOR,
        flags,
        len(sec_list),
        len(sec_bytes),
        0,
        artifact_id,
        b"\x00" * 8,
    )
    hdr_crc = _header_fnv1a_32(draft_hdr)
    final_blob = (
        HEADER_STRUCT.pack(
            MAGIC,
            VERSION_MAJOR,
            VERSION_MINOR,
            flags,
            len(sec_list),
            len(sec_bytes),
            hdr_crc,
            artifact_id,
            b"\x00" * 8,
        )
        + sec_bytes
    )

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(final_blob)
    sha256_hex = hashlib.sha256(final_blob).hexdigest()
    return {
        "out_path": str(dst),
        "profile": profile,
        "ttape_bytes": len(final_blob),
        "ttape_sha256": sha256_hex,
        "hybrid_ddr_mib": round(hybrid_ddr_mib, 4),
        "n_layers": n_layers,
        "vocab_size": vocab_size,
        "dense_tensors": len(weight_chunks),
    }


def fetch_hf_checkpoint(
    repo_id: str,
    out_dir: Path | str,
    *,
    revision: str = "main",
    files: tuple[str, ...] = ("config.json", "tokenizer.json", "model.safetensors"),
    expected_sha256: dict[str, str] | None = None,
    timeout_s: float = 60.0,
) -> dict[str, object]:
    """Download M1 checkpoint assets from Hugging Face and verify SHA-256 checksums."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    exp_map = expected_sha256 or {}
    file_records: dict[str, dict[str, object]] = {}

    for fname in files:
        fpath = dest / fname
        fpath.parent.mkdir(parents=True, exist_ok=True)
        exp_sha = exp_map.get(fname)
        if fpath.exists() and exp_sha is not None:
            cur_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            if cur_sha == exp_sha.lower():
                file_records[fname] = {"bytes": fpath.stat().st_size, "sha256": cur_sha}
                continue

        url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{fname}"
        req = urllib.request.Request(url, headers={"User-Agent": "setun-ttape-fetcher/0.1"})
        h = hashlib.sha256()
        n_bytes = 0
        header_sha: str | None = None
        tmp_part = fpath.with_suffix(fpath.suffix + ".part")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp_part.open("wb") as wf:
            final_url = getattr(resp, "url", "") or ""
            redirected_off_hf = (
                final_url.startswith("http") and "://huggingface.co/" not in final_url
            )
            xet_hash = (resp.headers.get("X-Xet-Hash") or "").strip().strip('"').lower()
            fallback_etag = "" if redirected_off_hf else (resp.headers.get("ETag") or "")
            raw_etag = resp.headers.get("X-Linked-ETag") or fallback_etag
            clean_etag = raw_etag.strip().strip('"').removeprefix("W/").strip('"')
            if (
                len(clean_etag) == 64
                and all(c in "0123456789abcdefABCDEF" for c in clean_etag)
                and clean_etag.lower() != xet_hash
            ):
                header_sha = clean_etag.lower()
            elif redirected_off_hf and exp_sha is None:
                import json as _json

                api_req = urllib.request.Request(
                    f"https://huggingface.co/api/models/{repo_id}/tree/{revision}?recursive=true",
                    headers={"User-Agent": "setun-ttape-fetcher/0.1"},
                )
                with urllib.request.urlopen(api_req, timeout=timeout_s) as api_resp:
                    tree_items = _json.loads(api_resp.read().decode("utf-8"))
                if isinstance(tree_items, list):
                    for item in tree_items:
                        if isinstance(item, dict) and item.get("path") == fname:
                            lfs = item.get("lfs")
                            if isinstance(lfs, dict) and isinstance(lfs.get("oid"), str):
                                oid = lfs["oid"].removeprefix("sha256:").lower()
                                if len(oid) == 64:
                                    header_sha = oid
                            break
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                wf.write(chunk)
                h.update(chunk)
                n_bytes += len(chunk)

        got_sha = h.hexdigest()
        target_sha = exp_sha.lower() if exp_sha is not None else header_sha
        if target_sha is not None and got_sha != target_sha:
            tmp_part.unlink(missing_ok=True)
            raise ChecksumVerificationError(
                f"[hf_bitnet_to_ttape] SHA-256 mismatch for {fname}: "
                f"expected {target_sha}, got {got_sha}."
            )
        tmp_part.replace(fpath)
        file_records[fname] = {"bytes": n_bytes, "sha256": got_sha}

    manifest = {
        "repo_id": repo_id,
        "revision": revision,
        "files": file_records,
    }
    (dest / "fetch_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def generate_models_markdown(m0_ttape_path: Path = DEFAULT_M0_TTAPE) -> str:
    """Generate docs/models.md from M0 .ttape & HF M1 metadata (Tasks 1.1 & 7.1)."""
    m0_raw = m0_ttape_path.read_bytes()
    m0_sha = hashlib.sha256(m0_raw).hexdigest()
    m0_mod = load_m0_model(m0_raw)
    c_tiny = m0_mod.config
    c_small = PRESET_CONFIGS["small"]

    lines = [
        "# Reference & Toy Models (`docs/models.md`)",
        "",
        "*(Auto-generated by `python3 -m scripts.hf_bitnet_to_ttape render-models-md` "
        "— do not edit by hand.)*",
        "",
        "## 1. M0 — Deterministic Toy Ternary Transformer (Season 2 & Season 3)",
        "",
        "`M0` is a deterministic, seeded random model sharing the core blocks of `M1` "
        "at miniature dimensions so Verilator sims and FPGA bring-up run in seconds.",
        "",
        "| Parameter | `tiny` (`models/m0_toy.ttape`) | `small` (Nightly) |",
        "|---|---|---|",
        f"| **Layers (`n_layers`)** | {c_tiny.n_layers} | {c_small.n_layers} |",
        f"| **Hidden dimension (`d_model`)** | {c_tiny.d_model} | {c_small.d_model} |",
        f"| **Query heads (`n_heads`)** | {c_tiny.n_heads} | {c_small.n_heads} |",
        f"| **KV heads (`n_kv_heads`, GQA)** | {c_tiny.n_kv_heads} | {c_small.n_kv_heads} |",
        f"| **Head dimension (`head_dim`)** | {c_tiny.head_dim} | {c_small.head_dim} |",
        f"| **FFN intermediate (`ffn_dim`, SwiGLU)** | {c_tiny.ffn_dim} | {c_small.ffn_dim} |",
        f"| **Vocabulary size (`vocab_size`)** | {c_tiny.vocab_size} | {c_small.vocab_size} |",
        f"| **Max sequence (`max_seq_len`)** | {c_tiny.max_seq_len} | {c_small.max_seq_len} |",
        f"| **Group size (`G`) / Lanes (`L`)** | {c_tiny.group_size} / {c_tiny.lanes} "
        f"| {c_small.group_size} / {c_small.lanes} |",
        f"| **RoPE `theta` / `rms_eps`** | {c_tiny.rope_theta:.1f} / {c_tiny.rms_eps:g} "
        f"| {c_small.rope_theta:.1f} / {c_small.rms_eps:g} |",
        "| **Norm / Activation / Pos** | RMSNorm + QK-norm / SiLU (SwiGLU) / RoPE "
        "| RMSNorm + QK-norm / SiLU (SwiGLU) / RoPE |",
        "| **Embeddings** | Tied (`tok_embeddings` == LM head) "
        "| Tied (`tok_embeddings` == LM head) |",
        f"| **Committed `.ttape` size / SHA-256** | `{len(m0_raw):,} B` "
        f"(`{m0_sha[:16]}...`) | Generated on demand (`scripts/make_toy.py`) |",
        "| **License** | BSD-2-Clause (`setun` synthetic seed `1958`) | BSD-2-Clause |",
        "",
        "### Logit Entropy & Random-Weight Note",
        "For `vocab_size = 256`, max uniform entropy is $\\ln(256) \\approx 5.545$ nats; "
        "a healthy `M0` forward pass must stay strictly within **`[3.5, 5.54]` nats**.",
        "",
        "> **Why error budgets are judged on `M1`, not `M0`:** Seeded random weights (`M0`) follow "
        "sub-Gaussian distributions with **no emergent activation outliers**. Quantization error "
        "budgets (perplexity delta `<= +2%` and top-1 agreement `>= 95%`) are evaluated strictly "
        "on real trained weights in `M1` (`ADR-006`).",
        "",
        "---",
        "",
        "## 2. M1 — Real Trained 1.58-Bit / 1-Bit Models (`ADR-006`, Task `1.1`)",
        "",
        f"Default benchmark (`ADR-006`): **`{PRIMARY_M1_REPO_ID}`** (fits every "
        "`512 MiB` and `1,024 MiB` board in Track A hybrid and Track B full modes).",
        "",
        "| Model (`repo_id`) | Role | Layers | `d_model` | Heads (`Q/KV`) | `head_dim` "
        "| `ffn_dim` | `vocab` | `ctx` | Norm / Act / RoPE `theta` | Tied Emb "
        "| Encoding | License |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for spec in CANDIDATE_M1_SPECS.values():
        lines.append(
            f"| [`{spec.repo_id}`]({spec.source_url}) | {spec.role} | {spec.n_layers} | "
            f"{spec.d_model} | {spec.n_heads}/{spec.n_kv_heads} | {spec.head_dim} | "
            f"{spec.ffn_dim} | {spec.vocab_size:,} | {spec.max_seq_len} | "
            f"{spec.norm_type} / {spec.activation} / `{spec.rope_theta:g}` | "
            f"{'Yes' if spec.tie_embeddings else 'No'} | {spec.weight_encoding} "
            f"| `{spec.license_spdx}` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Hardware DDR3 Memory Budget Matrix (`G = 128`, `ctx = 1024`, Task `7.1`)",
            "",
            "| Model (`repo_id`) | Packed Trits (`MiB`) | `u16` Scales (`MiB`) "
            "| DMA Buffers (`MiB`) | **Track A Hybrid DDR (`MiB`)** "
            "| `ctx=1024` KV (`MiB`) | FP16 Emb (`MiB`) "
            "| **Track B Full DDR (`MiB`)** | `512 MiB` ECPIX-5 "
            "| `1,024 MiB` DE10-Nano |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )

    for spec in CANDIDATE_M1_SPECS.values():
        b = compute_ddr_memory_budget(spec, group_size=128, context_len=1024)
        ecp_status = (
            "Hybrid + Full"
            if b["fits_ecpix5_full"]
            else ("Hybrid only" if b["fits_ecpix5_hybrid"] else "Exceeds 512 MiB")
        )
        de10_status = (
            "Hybrid + Full"
            if b["fits_de10nano_full"]
            else ("Hybrid only" if b["fits_de10nano_hybrid"] else "Exceeds 1 GiB")
        )
        lines.append(
            f"| `{spec.repo_id}` | {b['trit_mib']:.2f} | {b['scale_mib']:.2f} | "
            f"{b['scratch_mib']:.2f} | **{b['hybrid_ddr_mib']:.2f}** | "
            f"{b['kv_cache_mib']:.2f} | {b['embed_fp16_mib']:.2f} | "
            f"**{b['full_ddr_mib']:.2f}** | {ecp_status} | {de10_status} |"
        )

    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert HF 1.58-bit checkpoints to frozen TTAPE v1.0 & render docs/models.md."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    c_fetch = sub.add_parser("fetch", help="Download and SHA-256 verify HF M1 checkpoint assets")
    c_fetch.add_argument("--repo-id", default=PRIMARY_M1_REPO_ID)
    c_fetch.add_argument("--revision", default="main")
    c_fetch.add_argument("--out-dir", type=Path, default=Path("build/hf_models/m1"))

    c_conv = sub.add_parser("convert", help="Pack local HF checkpoint dir into frozen TTAPE v1.0")
    c_conv.add_argument("--hf-dir", type=Path, required=True)
    c_conv.add_argument("--out", type=Path, required=True)
    c_conv.add_argument("--group-size", type=int, choices=VALID_GROUP_SIZES, default=128)
    c_conv.add_argument("--scale-mode", choices=("per_tensor", "grouped"), default="per_tensor")
    c_conv.add_argument("--profile", choices=("extended", "grouped"), default="extended")
    c_conv.add_argument("--max-ddr-mib", type=float, default=None)

    c_md = sub.add_parser("render-models-md", help="Regenerate docs/models.md from metadata")
    c_md.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "models.md")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "fetch":
        man = fetch_hf_checkpoint(args.repo_id, args.out_dir, revision=args.revision)
        print(json.dumps(man, indent=2))
        return 0
    if args.cmd == "convert":
        rep = convert_hf_dir_to_ttape(
            args.hf_dir,
            args.out,
            group_size=args.group_size,
            scale_mode=args.scale_mode,
            profile=args.profile,
            max_ddr_mib=args.max_ddr_mib,
        )
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "render-models-md":
        md = generate_models_markdown()
        args.out.write_text(md, encoding="utf-8")
        print(f"[hf_bitnet_to_ttape] wrote {args.out} ({len(md)} bytes)")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
