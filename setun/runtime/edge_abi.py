"""Zero-parse little-endian mmap edge ABI exporter & verifier (Task 8.1c).

Packs static tile launch descriptors (`.sched.bin`), 64-byte-aligned non-ternary host
tensors + optional BPE/Unigram vocabulary tables (`.weights.bin`), and a standalone C99
header (`setun_abi.h`) with FNV-1a-64 integrity stamps for external native edge runners.
"""

from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from setun.ref.format import _fnv1a_64
from setun.ref.m1 import PROJ_ORDER, M1Model, load_m1_model
from setun.runtime.schedule import M1LaunchSchedule, compile_m1_schedule
from setun.runtime.tokenizer import HFTokenizerLite
from setun.runtime.weight_loader import (
    build_m0_ddr_arena,
    export_ttape_sd_image,
    is_m1_ttape,
    report_from_ddr_manifest,
    verify_ttape_container,
)

SCHED_MAGIC = b"STSC"
WEIGHTS_MAGIC = b"STWT"
EDGE_ABI_VERSION = 1

ACT_SWIGLU = 0
ACT_RELU2 = 1
ACT_SILU = 2

DTYPE_FP32 = 0

SCHED_HEADER_STRUCT = struct.Struct("<4s11Iff8IQQQ16s")
PROJ_DESC_STRUCT = struct.Struct("<HH7IfI")
TILE_DESC_STRUCT = struct.Struct("<4H4I")

WEIGHTS_HEADER_STRUCT = struct.Struct("<4s9I3Q")
TENSOR_ENTRY_STRUCT = struct.Struct("<48sII4I3Q")
VOCAB_ENTRY_STRUCT = struct.Struct("<IIfI")
BPE_MERGE_STRUCT = struct.Struct("<IHHII")

assert SCHED_HEADER_STRUCT.size == 128
assert PROJ_DESC_STRUCT.size == 40
assert TILE_DESC_STRUCT.size == 24
assert WEIGHTS_HEADER_STRUCT.size == 64
assert TENSOR_ENTRY_STRUCT.size == 96
assert VOCAB_ENTRY_STRUCT.size == 16
assert BPE_MERGE_STRUCT.size == 16

PROJ_KIND_TO_ID = {name: idx for idx, name in enumerate(PROJ_ORDER)}
ID_TO_PROJ_KIND = {idx: name for idx, name in enumerate(PROJ_ORDER)}

SETUN_ABI_H_TEXT = """/* Auto-generated standalone C99 Edge ABI contract for Setun (Task 8.1c). */
#ifndef SETUN_ABI_H
#define SETUN_ABI_H

#include <stdint.h>

#define SETUN_SCHED_MAGIC_U32   0x43535453u /* "STSC" little-endian */
#define SETUN_WEIGHTS_MAGIC_U32 0x54575453u /* "STWT" little-endian */
#define SETUN_EDGE_ABI_VERSION  1u

#define SETUN_ACT_SWIGLU 0u
#define SETUN_ACT_RELU2  1u
#define SETUN_ACT_SILU   2u

#define SETUN_SCHED_FLAG_TIE_EMBEDDINGS (1u << 0)
#define SETUN_PROJ_FLAG_CAN_REUSE_ACTS  (1u << 0)

#define SETUN_TOK_FLAG_PRESENT       (1u << 0)
#define SETUN_TOK_FLAG_UNIGRAM       (1u << 1)
#define SETUN_TOK_FLAG_PREPEND_SPACE (1u << 2)

#define SETUN_DTYPE_FP32 0u

enum {
    SETUN_PROJ_Q    = 0,
    SETUN_PROJ_K    = 1,
    SETUN_PROJ_V    = 2,
    SETUN_PROJ_O    = 3,
    SETUN_PROJ_GATE = 4,
    SETUN_PROJ_UP   = 5,
    SETUN_PROJ_DOWN = 6
};

typedef struct {
    uint8_t  magic[4];
    uint32_t abi_version;
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t group_size;
    uint32_t lanes;
    float    rms_eps;
    float    rope_theta;
    uint32_t hidden_act;
    uint32_t flags;
    uint32_t base_addr;
    uint32_t act_addr;
    uint32_t out_addr;
    uint32_t hw_max_rows;
    uint32_t n_projections;
    uint32_t n_tiles;
    uint64_t arena_fnv1a_64;
    uint64_t schedule_fnv1a_64;
    uint64_t payload_fnv1a_64;
    char     model_type[16];
} setun_sched_header_t;

typedef struct {
    uint16_t layer_idx;
    uint16_t proj_kind;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t k_pad;
    uint32_t out_addr;
    uint32_t out_bytes;
    uint32_t first_tile_idx;
    uint32_t tile_count;
    float    unit_scale;
    uint32_t flags;
} setun_proj_desc_t;

typedef struct {
    uint16_t num_rows;
    uint16_t k_cols;
    uint16_t group_size;
    uint16_t shift;
    uint32_t weight_addr;
    uint32_t scale_addr;
    uint32_t out_addr;
    uint32_t reserved;
} setun_tile_desc_t;

typedef struct {
    uint8_t  magic[4];
    uint32_t abi_version;
    uint32_t n_tensors;
    uint32_t vocab_size;
    uint32_t n_merges;
    uint32_t tok_flags;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t unk_id;
    uint32_t reserved0;
    uint64_t vocab_table_offset;
    uint64_t arena_fnv1a_64;
    uint64_t payload_fnv1a_64;
} setun_weights_header_t;

typedef struct {
    char     name[48];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t byte_offset;
    uint64_t byte_length;
    uint64_t fnv1a_64;
} setun_tensor_entry_t;

typedef struct {
    uint32_t str_offset;
    uint32_t str_len;
    float    score;
    uint32_t reserved;
} setun_vocab_entry_t;

typedef struct {
    uint32_t a_offset;
    uint16_t a_len;
    uint16_t b_len;
    uint32_t b_offset;
    uint32_t rank;
} setun_bpe_merge_t;

typedef char setun_abi_chk_sched_hdr[(sizeof(setun_sched_header_t) == 128) ? 1 : -1];
typedef char setun_abi_chk_proj_desc[(sizeof(setun_proj_desc_t) == 40) ? 1 : -1];
typedef char setun_abi_chk_tile_desc[(sizeof(setun_tile_desc_t) == 24) ? 1 : -1];
typedef char setun_abi_chk_wt_hdr[(sizeof(setun_weights_header_t) == 64) ? 1 : -1];
typedef char setun_abi_chk_ten_ent[(sizeof(setun_tensor_entry_t) == 96) ? 1 : -1];
typedef char setun_abi_chk_voc_ent[(sizeof(setun_vocab_entry_t) == 16) ? 1 : -1];
typedef char setun_abi_chk_mrg_ent[(sizeof(setun_bpe_merge_t) == 16) ? 1 : -1];

#endif /* SETUN_ABI_H */
"""


@dataclass(frozen=True)
class EdgeExportReport:
    """Paths and FNV-1a-64 stamps produced by `export_m1_edge_bundle`."""

    sched_bin_path: Path
    weights_bin_path: Path
    abi_header_path: Path
    ddr_bin_path: Path | None
    ddr_manifest_path: Path | None
    n_projections: int
    n_tiles: int
    n_tensors: int
    vocab_size: int
    arena_fnv1a_64: int
    schedule_fnv1a_64: int
    sched_payload_fnv1a_64: int
    weights_payload_fnv1a_64: int


@dataclass(frozen=True)
class MmapScheduleView:
    """Parsed zero-copy summary of a verified `.sched.bin` artifact."""

    n_layers: int
    d_model: int
    ffn_dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab_size: int
    max_seq_len: int
    group_size: int
    lanes: int
    rms_eps: float
    rope_theta: float
    hidden_act: str
    tie_word_embeddings: bool
    base_addr: int
    act_addr: int
    out_addr: int
    hw_max_rows: int | None
    arena_fnv1a_64: int
    schedule_fnv1a_64: int
    payload_fnv1a_64: int
    model_type: str
    projections: tuple[dict[str, object], ...]
    tiles: tuple[dict[str, int], ...]


def _align_up(val: int, align: int = 64) -> int:
    rem = val % align
    return val if rem == 0 else val + (align - rem)


def _pack_fixed_ascii(text: str, width: int, field_name: str) -> bytes:
    raw = text.encode("utf-8")
    if len(raw) >= width:
        raise ValueError(
            f"[setun.runtime.edge_abi] {field_name}={text!r} ({len(raw)} B) exceeds "
            f"{width - 1}-byte NUL-terminated fixed field."
        )
    return raw + b"\x00" * (width - len(raw))


def _collect_host_tensors(model: M1Model) -> list[tuple[str, np.ndarray]]:
    items: list[tuple[str, np.ndarray]] = [
        ("tok_embeddings", np.ascontiguousarray(model.tok_embeddings, dtype="<f4")),
    ]
    for l_idx, layer in enumerate(model.layers):
        prefix = f"layers.{l_idx}"
        items.append((f"{prefix}.attn_norm", np.ascontiguousarray(layer.attn_norm, dtype="<f4")))
        items.append((f"{prefix}.ffn_norm", np.ascontiguousarray(layer.ffn_norm, dtype="<f4")))
        if layer.q_norm is not None:
            items.append((f"{prefix}.q_norm", np.ascontiguousarray(layer.q_norm, dtype="<f4")))
        if layer.k_norm is not None:
            items.append((f"{prefix}.k_norm", np.ascontiguousarray(layer.k_norm, dtype="<f4")))
        if layer.attn_sub_norm is not None:
            items.append(
                (f"{prefix}.attn_sub_norm", np.ascontiguousarray(layer.attn_sub_norm, dtype="<f4"))
            )
        if layer.ffn_sub_norm is not None:
            items.append(
                (f"{prefix}.ffn_sub_norm", np.ascontiguousarray(layer.ffn_sub_norm, dtype="<f4"))
            )
    items.append(("final_norm", np.ascontiguousarray(model.final_norm, dtype="<f4")))
    if model.lm_head is not None and not model.config.tie_word_embeddings:
        items.append(("lm_head", np.ascontiguousarray(model.lm_head, dtype="<f4")))
    items.append(("rope_cos", np.ascontiguousarray(model.rope_cos, dtype="<f4")))
    items.append(("rope_sin", np.ascontiguousarray(model.rope_sin, dtype="<f4")))
    return items


def _pack_sched_bin(model: M1Model, schedule: M1LaunchSchedule) -> tuple[bytes, int, int, int]:
    cfg = model.config
    if cfg.hidden_act == "swiglu":
        act_id = ACT_SWIGLU
    elif cfg.hidden_act in ("relu2", "relu_squared"):
        act_id = ACT_RELU2
    elif cfg.hidden_act == "silu":
        act_id = ACT_SILU
    else:
        raise ValueError(f"[setun.runtime.edge_abi] Unsupported hidden_act {cfg.hidden_act!r}.")

    proj_buf = bytearray()
    tile_buf = bytearray()
    tile_cursor = 0
    n_projs = 0

    for l_idx in range(cfg.n_layers):
        layer = model.layers[l_idx]
        for p_name in PROJ_ORDER:
            psched = schedule.projections[(l_idx, p_name)]
            can_reuse = 1 if p_name in ("k_proj", "v_proj", "up_proj") else 0
            u_scale = float(layer.proj_scales[p_name])
            t_cnt = len(psched.tiles)
            proj_buf.extend(
                PROJ_DESC_STRUCT.pack(
                    l_idx,
                    PROJ_KIND_TO_ID[p_name],
                    psched.n_rows,
                    psched.k_cols,
                    psched.k_pad,
                    psched.out_addr,
                    psched.out_bytes,
                    tile_cursor,
                    t_cnt,
                    u_scale,
                    can_reuse,
                )
            )
            for t in psched.tiles:
                tile_buf.extend(
                    TILE_DESC_STRUCT.pack(
                        t.num_rows,
                        t.k_cols,
                        t.group_size,
                        t.shift,
                        t.weight_addr,
                        t.scale_addr,
                        t.out_addr,
                        0,
                    )
                )
            tile_cursor += t_cnt
            n_projs += 1

    payload = bytes(proj_buf) + bytes(tile_buf)
    payload_crc = _fnv1a_64(payload)
    flags = 1 if cfg.tie_word_embeddings else 0
    hdr = SCHED_HEADER_STRUCT.pack(
        SCHED_MAGIC,
        EDGE_ABI_VERSION,
        cfg.n_layers,
        cfg.d_model,
        cfg.ffn_dim,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.vocab_size,
        cfg.max_seq_len,
        cfg.group_size,
        cfg.lanes,
        float(cfg.rms_eps),
        float(cfg.rope_theta),
        act_id,
        flags,
        schedule.base_addr,
        schedule.act_addr,
        schedule.out_addr,
        0 if schedule.hw_max_rows is None else int(schedule.hw_max_rows),
        n_projs,
        tile_cursor,
        schedule.arena_fnv1a_64,
        schedule.schedule_fnv1a_64,
        payload_crc,
        _pack_fixed_ascii(cfg.model_type, 16, "model_type"),
    )
    return hdr + payload, n_projs, tile_cursor, payload_crc


def _pack_tokenizer_blob(tok: HFTokenizerLite, vocab_limit: int) -> tuple[bytes, int, int, int]:
    max_id = max(tok.id_to_tok.keys(), default=-1)
    n_vocab = max(vocab_limit, max_id + 1)
    str_pool = bytearray()
    vocab_entries = bytearray()

    for tid in range(n_vocab):
        piece = tok.id_to_tok.get(tid, "")
        raw_p = piece.encode("utf-8")
        off = len(str_pool)
        str_pool.extend(raw_p)
        score = float(tok.unigram_scores.get(piece, 0.0))
        vocab_entries.extend(VOCAB_ENTRY_STRUCT.pack(off, len(raw_p), score, 0))

    sorted_merges = sorted(tok.bpe_ranks.items(), key=lambda kv: kv[1])
    merge_entries = bytearray()
    for (part_a, part_b), rank in sorted_merges:
        ba = part_a.encode("utf-8")
        bb = part_b.encode("utf-8")
        off_a = len(str_pool)
        str_pool.extend(ba)
        off_b = len(str_pool)
        str_pool.extend(bb)
        merge_entries.extend(BPE_MERGE_STRUCT.pack(off_a, len(ba), len(bb), off_b, int(rank)))

    tok_flags = 1
    if tok.model_type == "Unigram":
        tok_flags |= 2
    if tok.prepend_space:
        tok_flags |= 4
    blob = bytes(vocab_entries) + bytes(merge_entries) + bytes(str_pool)
    return blob, n_vocab, len(sorted_merges), tok_flags


def _pack_weights_bin(
    model: M1Model,
    arena_fnv1a_64: int,
    tokenizer: HFTokenizerLite | None,
) -> tuple[bytes, int, int, int]:
    tensors = _collect_host_tensors(model)
    n_tensors = len(tensors)
    dir_end = WEIGHTS_HEADER_STRUCT.size + n_tensors * TENSOR_ENTRY_STRUCT.size
    data_start = _align_up(dir_end, 64)

    body = bytearray(b"\x00" * (data_start - WEIGHTS_HEADER_STRUCT.size))
    entries_buf = bytearray()

    for name, arr in tensors:
        cur_file_off = _align_up(WEIGHTS_HEADER_STRUCT.size + len(body), 64)
        pad_len = cur_file_off - (WEIGHTS_HEADER_STRUCT.size + len(body))
        if pad_len:
            body.extend(b"\x00" * pad_len)
        raw = arr.tobytes(order="C")
        shape4 = list(arr.shape) + [1] * (4 - arr.ndim)
        t_crc = _fnv1a_64(raw)
        entries_buf.extend(
            TENSOR_ENTRY_STRUCT.pack(
                _pack_fixed_ascii(name, 48, "tensor_name"),
                DTYPE_FP32,
                arr.ndim,
                shape4[0],
                shape4[1],
                shape4[2],
                shape4[3],
                cur_file_off,
                len(raw),
                t_crc,
            )
        )
        body.extend(raw)

    body[: len(entries_buf)] = entries_buf

    if tokenizer is not None:
        vocab_off = _align_up(WEIGHTS_HEADER_STRUCT.size + len(body), 8)
        body.extend(b"\x00" * (vocab_off - (WEIGHTS_HEADER_STRUCT.size + len(body))))
        tok_blob, n_vocab, n_merges, tok_flags = _pack_tokenizer_blob(
            tokenizer, model.config.vocab_size
        )
        body.extend(tok_blob)
        bos_id, eos_id, unk_id = tokenizer.bos_id, tokenizer.eos_id, tokenizer.unk_id
    else:
        vocab_off, n_vocab, n_merges, tok_flags = 0, 0, 0, 0
        bos_id, eos_id, unk_id = 1, 2, 0

    payload_bytes = bytes(body)
    payload_crc = _fnv1a_64(payload_bytes)
    hdr = WEIGHTS_HEADER_STRUCT.pack(
        WEIGHTS_MAGIC,
        EDGE_ABI_VERSION,
        n_tensors,
        n_vocab,
        n_merges,
        tok_flags,
        bos_id,
        eos_id,
        unk_id,
        0,
        vocab_off,
        arena_fnv1a_64,
        payload_crc,
    )
    return hdr + payload_bytes, n_tensors, n_vocab, payload_crc


def export_m1_edge_bundle(
    ttape_path: Path | str,
    out_dir: Path | str,
    *,
    tokenizer_path: Path | str | None = None,
    ddr_manifest: Path | str | None = None,
    base_addr: int = 0x4000_0000,
    hw_max_rows: int | None = None,
    include_ddr_bin: bool = False,
) -> EdgeExportReport:
    """Export `.sched.bin`, `.weights.bin`, and `setun_abi.h` for external native runners."""
    src = Path(ttape_path)
    verify_ttape_container(src)
    if not is_m1_ttape(src):
        raise ValueError(f"[setun.runtime.edge_abi] {src} is not an M1 TTAPE-extended checkpoint.")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = load_m1_model(src)
    tok = HFTokenizerLite.from_file(tokenizer_path) if tokenizer_path is not None else None

    ddr_bin_path: Path | None = None
    ddr_manifest_path: Path | None = None

    if ddr_manifest is not None:
        wl_rep, ddr_bin_path = report_from_ddr_manifest(model, ddr_manifest)
        ddr_manifest_path = Path(ddr_manifest)
    elif include_ddr_bin:
        sd_rep = export_ttape_sd_image(src, out, base_addr=base_addr)
        wl_rep, ddr_bin_path = report_from_ddr_manifest(model, sd_rep.manifest_path)
        ddr_manifest_path = sd_rep.manifest_path
    else:
        arena = build_m0_ddr_arena(model, base_addr=base_addr)
        from setun.runtime.weight_loader import WeightLoadReport

        wl_rep = WeightLoadReport(
            model_name=arena.model_name,
            base_addr=arena.base_addr,
            arena_size_bytes=len(arena.arena_bytes),
            total_footprint_bytes=arena.total_footprint_bytes,
            act_addr=arena.act_addr,
            out_addr=arena.out_addr,
            header_fnv1a_32=0,
            artifact_id_fnv1a_64=0,
            arena_fnv1a_32=arena.arena_fnv1a_32,
            arena_fnv1a_64=arena.arena_fnv1a_64,
            verified=True,
            write_elapsed_s=0.0,
            write_mb_per_sec=0.0,
            verify_elapsed_s=0.0,
            verify_mb_per_sec=0.0,
            projections=arena.projections,
        )

    schedule = compile_m1_schedule(model, wl_rep, hw_max_rows=hw_max_rows)
    sched_bytes, n_projs, n_tiles, sched_pay_crc = _pack_sched_bin(model, schedule)
    wt_bytes, n_tensors, n_vocab, wt_pay_crc = _pack_weights_bin(model, wl_rep.arena_fnv1a_64, tok)

    stem = src.stem
    sched_path = out / f"{stem}.sched.bin"
    wt_path = out / f"{stem}.weights.bin"
    abi_path = out / "setun_abi.h"

    sched_path.write_bytes(sched_bytes)
    wt_path.write_bytes(wt_bytes)
    abi_path.write_text(SETUN_ABI_H_TEXT, encoding="utf-8")

    return EdgeExportReport(
        sched_bin_path=sched_path,
        weights_bin_path=wt_path,
        abi_header_path=abi_path,
        ddr_bin_path=ddr_bin_path,
        ddr_manifest_path=ddr_manifest_path,
        n_projections=n_projs,
        n_tiles=n_tiles,
        n_tensors=n_tensors,
        vocab_size=n_vocab,
        arena_fnv1a_64=wl_rep.arena_fnv1a_64,
        schedule_fnv1a_64=schedule.schedule_fnv1a_64,
        sched_payload_fnv1a_64=sched_pay_crc,
        weights_payload_fnv1a_64=wt_pay_crc,
    )


def verify_and_inspect_edge_bundle(
    sched_bin_path: Path | str,
    weights_bin_path: Path | str,
) -> tuple[MmapScheduleView, dict[str, np.ndarray], list[str]]:
    """Zero-copy `mmap` parse + FNV-1a-64 integrity check over `.sched.bin` & `.weights.bin`."""
    sp = Path(sched_bin_path)
    wp = Path(weights_bin_path)

    with sp.open("rb") as sf, mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ) as smm:
        if len(smm) < SCHED_HEADER_STRUCT.size:
            raise ValueError(f"[setun.runtime.edge_abi] {sp} truncated (< 128 B header).")
        (
            magic,
            ver,
            n_layers,
            d_model,
            ffn_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            group_size,
            lanes,
            rms_eps,
            rope_theta,
            act_id,
            flags,
            base_addr,
            act_addr,
            out_addr,
            hw_max_rows,
            n_projs,
            n_tiles,
            arena_crc,
            sched_crc,
            exp_pay_crc,
            mtype_raw,
        ) = SCHED_HEADER_STRUCT.unpack_from(smm, 0)
        if magic != SCHED_MAGIC or ver != EDGE_ABI_VERSION:
            raise ValueError(
                f"[setun.runtime.edge_abi] Invalid .sched.bin magic/version in {sp}: "
                f"{magic!r} v{ver}."
            )
        payload_raw = smm[SCHED_HEADER_STRUCT.size :]
        exp_len = n_projs * PROJ_DESC_STRUCT.size + n_tiles * TILE_DESC_STRUCT.size
        if len(payload_raw) != exp_len:
            raise ValueError(
                f"[setun.runtime.edge_abi] .sched.bin payload size mismatch in {sp}: "
                f"expected {exp_len}, found {len(payload_raw)}."
            )
        act_pay_crc = _fnv1a_64(payload_raw)
        if act_pay_crc != exp_pay_crc:
            raise ValueError(
                f"[setun.runtime.edge_abi] .sched.bin FNV-1a-64 mismatch in {sp}: "
                f"expected 0x{exp_pay_crc:016x}, computed 0x{act_pay_crc:016x}."
            )

        projs: list[dict[str, object]] = []
        off = SCHED_HEADER_STRUCT.size
        for _ in range(n_projs):
            (
                l_idx,
                p_kind,
                n_rows,
                k_cols,
                k_pad,
                p_out_addr,
                p_out_bytes,
                first_t,
                t_cnt,
                u_scale,
                p_flags,
            ) = PROJ_DESC_STRUCT.unpack_from(smm, off)
            projs.append(
                {
                    "layer_idx": l_idx,
                    "proj_name": ID_TO_PROJ_KIND[p_kind],
                    "n_rows": n_rows,
                    "k_cols": k_cols,
                    "k_pad": k_pad,
                    "out_addr": p_out_addr,
                    "out_bytes": p_out_bytes,
                    "first_tile_idx": first_t,
                    "tile_count": t_cnt,
                    "unit_scale": u_scale,
                    "can_reuse_acts": bool(p_flags & 1),
                }
            )
            off += PROJ_DESC_STRUCT.size

        tiles: list[dict[str, int]] = []
        for _ in range(n_tiles):
            nr, kc, gs, sh, wa, sa, oa, _ = TILE_DESC_STRUCT.unpack_from(smm, off)
            tiles.append(
                {
                    "num_rows": nr,
                    "k_cols": kc,
                    "group_size": gs,
                    "shift": sh,
                    "weight_addr": wa,
                    "scale_addr": sa,
                    "out_addr": oa,
                }
            )
            off += TILE_DESC_STRUCT.size

        sched_view = MmapScheduleView(
            n_layers=n_layers,
            d_model=d_model,
            ffn_dim=ffn_dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            group_size=group_size,
            lanes=lanes,
            rms_eps=rms_eps,
            rope_theta=rope_theta,
            hidden_act={ACT_SWIGLU: "swiglu", ACT_RELU2: "relu2", ACT_SILU: "silu"}[act_id],
            tie_word_embeddings=bool(flags & 1),
            base_addr=base_addr,
            act_addr=act_addr,
            out_addr=out_addr,
            hw_max_rows=None if hw_max_rows == 0 else hw_max_rows,
            arena_fnv1a_64=arena_crc,
            schedule_fnv1a_64=sched_crc,
            payload_fnv1a_64=exp_pay_crc,
            model_type=mtype_raw.split(b"\x00", 1)[0].decode("utf-8"),
            projections=tuple(projs),
            tiles=tuple(tiles),
        )

    tensors_out: dict[str, np.ndarray] = {}
    vocab_out: list[str] = []
    with wp.open("rb") as wf, mmap.mmap(wf.fileno(), 0, access=mmap.ACCESS_READ) as wmm:
        if len(wmm) < WEIGHTS_HEADER_STRUCT.size:
            raise ValueError(f"[setun.runtime.edge_abi] {wp} truncated (< 64 B header).")
        (
            w_magic,
            w_ver,
            n_tensors,
            w_vocab_sz,
            n_merges,
            tok_flags,
            _bos,
            _eos,
            _unk,
            _res0,
            vocab_off,
            w_arena_crc,
            w_exp_pay_crc,
        ) = WEIGHTS_HEADER_STRUCT.unpack_from(wmm, 0)
        if w_magic != WEIGHTS_MAGIC or w_ver != EDGE_ABI_VERSION:
            raise ValueError(
                f"[setun.runtime.edge_abi] Invalid .weights.bin magic/version in {wp}: "
                f"{w_magic!r} v{w_ver}."
            )
        if w_arena_crc != sched_view.arena_fnv1a_64:
            raise ValueError(
                "[setun.runtime.edge_abi] Arena FNV-1a-64 mismatch between .sched.bin "
                f"(0x{sched_view.arena_fnv1a_64:016x}) and .weights.bin (0x{w_arena_crc:016x})."
            )
        w_act_pay_crc = _fnv1a_64(wmm[WEIGHTS_HEADER_STRUCT.size :])
        if w_act_pay_crc != w_exp_pay_crc:
            raise ValueError(
                f"[setun.runtime.edge_abi] .weights.bin FNV-1a-64 mismatch in {wp}: "
                f"expected 0x{w_exp_pay_crc:016x}, computed 0x{w_act_pay_crc:016x}."
            )

        toff = WEIGHTS_HEADER_STRUCT.size
        for _ in range(n_tensors):
            (
                raw_name,
                dtype,
                ndim,
                s0,
                s1,
                s2,
                s3,
                b_off,
                b_len,
                exp_tcrc,
            ) = TENSOR_ENTRY_STRUCT.unpack_from(wmm, toff)
            if (b_off % 64) != 0:
                raise ValueError(
                    f"[setun.runtime.edge_abi] Tensor byte_offset {b_off} is not 64B-aligned."
                )
            t_slice = wmm[b_off : b_off + b_len]
            if _fnv1a_64(t_slice) != exp_tcrc:
                raise ValueError("[setun.runtime.edge_abi] Tensor FNV-1a-64 mismatch.")
            assert dtype == DTYPE_FP32
            shape = (s0, s1, s2, s3)[:ndim]
            name = raw_name.split(b"\x00", 1)[0].decode("utf-8")
            tensors_out[name] = np.frombuffer(t_slice, dtype="<f4").reshape(shape).copy()
            toff += TENSOR_ENTRY_STRUCT.size

        if (tok_flags & 1) and vocab_off > 0:
            str_pool_base = (
                vocab_off + w_vocab_sz * VOCAB_ENTRY_STRUCT.size + n_merges * BPE_MERGE_STRUCT.size
            )
            for v_idx in range(w_vocab_sz):
                s_off, s_len, _sc, _r = VOCAB_ENTRY_STRUCT.unpack_from(
                    wmm, vocab_off + v_idx * VOCAB_ENTRY_STRUCT.size
                )
                p0 = str_pool_base + s_off
                raw_tok = wmm[p0 : p0 + s_len]
                vocab_out.append(raw_tok.decode("utf-8"))

    return sched_view, tensors_out, vocab_out
