"""Task 6.4: .ttape DDR weight loader & SD-card image exporter with FNV-1a verification."""

from __future__ import annotations

import json
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from setun.ref.format import (
    FLAG_RESERVED_MASK,
    HEADER_STRUCT,
    MAGIC,
    SECTION_HEADER_STRUCT,
    TAG_FP32_AUX,
    TAG_WEIGHTS,
    VERSION_MAJOR,
    VERSION_MINOR,
    PackedTernaryTensor,
    _fnv1a_32,
    _fnv1a_64,
    _header_fnv1a_32,
)
from setun.ref.m0 import M0Model, load_m0_model
from setun.ref.m1 import M1Model, load_m1_model

if TYPE_CHECKING:
    from setun.runtime.driver import AccelDriver

PROJ_NAMES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class WeightLoaderChecksumError(ValueError):
    """Raised when .ttape container, DDR readback, or SD image FNV-1a verification fails."""


def _align16(addr: int) -> int:
    return (addr + 15) & ~15


@dataclass(frozen=True)
class TTapeChecksumSummary:
    """Verified FNV-1a checksums extracted from a TTAPE v1.0 container."""

    header_fnv1a_32: int
    artifact_id_fnv1a_64: int
    section_fnv1a_32: dict[int, int]
    file_bytes: int


@dataclass(frozen=True)
class StagedProjection:
    """Physical DDR addresses and FNV-1a-32 digests for one packed ternary projection."""

    name: str
    w_addr: int
    w_bytes: int
    w_fnv1a_32: int
    s_addr: int
    s_bytes: int
    s_fnv1a_32: int
    proj: PackedTernaryTensor


@dataclass(frozen=True)
class DDRWeightArena:
    """Contiguous 16-byte-aligned DDR arena image and runtime scratch map."""

    model_name: str
    base_addr: int
    arena_bytes: bytes
    arena_fnv1a_32: int
    arena_fnv1a_64: int
    act_addr: int
    out_addr: int
    total_footprint_bytes: int
    projections: dict[str, StagedProjection]


@dataclass(frozen=True)
class WeightLoadReport:
    """Telemetry and FNV-1a verification summary from staging weights into DDR."""

    model_name: str
    base_addr: int
    arena_size_bytes: int
    total_footprint_bytes: int
    act_addr: int
    out_addr: int
    header_fnv1a_32: int | None
    artifact_id_fnv1a_64: int | None
    arena_fnv1a_32: int
    arena_fnv1a_64: int
    verified: bool
    write_elapsed_s: float
    write_mb_per_sec: float
    verify_elapsed_s: float
    verify_mb_per_sec: float
    projections: dict[str, StagedProjection]


@dataclass(frozen=True)
class SDImageExportReport:
    """Summary of an exported raw DDR binary image + JSON manifest for SD-card preload."""

    bin_path: Path
    manifest_path: Path
    arena_size_bytes: int
    header_fnv1a_32: int
    artifact_id_fnv1a_64: int
    arena_fnv1a_32: int
    arena_fnv1a_64: int
    elapsed_s: float
    mb_per_sec: float
    uboot_fatload_cmd: str


def verify_ttape_container(ttape_path: Path | str) -> TTapeChecksumSummary:
    """Verify TTAPE v1.0 header FNV-1a-32, 64-bit artifact_id, and all section FNV-1a-32s."""
    path = Path(ttape_path)
    blob = path.read_bytes()
    if len(blob) < HEADER_STRUCT.size:
        raise WeightLoaderChecksumError(
            f"[setun.runtime.weight_loader] {path}: truncated header ({len(blob)} < 32 bytes)."
        )

    (
        magic,
        ver_major,
        ver_minor,
        flags,
        section_count,
        total_len,
        hdr_crc,
        artifact_id,
        reserved,
    ) = HEADER_STRUCT.unpack(blob[: HEADER_STRUCT.size])

    if magic != MAGIC:
        raise WeightLoaderChecksumError(
            f"[setun.runtime.weight_loader] {path}: expected TTAP magic {MAGIC!r}, got {magic!r}."
        )
    if (ver_major, ver_minor) != (VERSION_MAJOR, VERSION_MINOR):
        raise WeightLoaderChecksumError(
            f"[setun.runtime.weight_loader] {path}: unsupported version {ver_major}.{ver_minor}."
        )
    if any(b != 0 for b in reserved) or (flags & FLAG_RESERVED_MASK) != 0:
        raise WeightLoaderChecksumError(
            f"[setun.runtime.weight_loader] {path}: invalid header flags/reserved bytes."
        )

    calc_hdr = _header_fnv1a_32(blob[: HEADER_STRUCT.size])
    if calc_hdr != hdr_crc:
        raise WeightLoaderChecksumError(
            f"[setun.runtime.weight_loader] {path}: header FNV-1a-32 mismatch "
            f"(expected 0x{calc_hdr:08x}, got 0x{hdr_crc:08x})."
        )

    if len(blob) - HEADER_STRUCT.size != total_len:
        raise WeightLoaderChecksumError(
            f"[setun.runtime.weight_loader] {path}: payload length mismatch "
            f"(expected {total_len}, got {len(blob) - HEADER_STRUCT.size})."
        )

    sec_stream = blob[HEADER_STRUCT.size :]
    calc_art = _fnv1a_64(sec_stream)
    if calc_art != artifact_id:
        raise WeightLoaderChecksumError(
            f"[setun.runtime.weight_loader] {path}: artifact_id FNV-1a-64 mismatch "
            f"(expected 0x{calc_art:016x}, got 0x{artifact_id:016x})."
        )

    off = 0
    sec_crcs: dict[int, int] = {}
    for idx in range(section_count):
        if off + SECTION_HEADER_STRUCT.size > len(sec_stream):
            raise WeightLoaderChecksumError(
                f"[setun.runtime.weight_loader] {path}: truncated section {idx} header."
            )
        tag, _sflags, slen, scrc = SECTION_HEADER_STRUCT.unpack(
            sec_stream[off : off + SECTION_HEADER_STRUCT.size]
        )
        pay_start = off + SECTION_HEADER_STRUCT.size
        pay_end = pay_start + slen
        if pay_end > len(sec_stream) or not (TAG_WEIGHTS <= tag <= TAG_FP32_AUX):
            raise WeightLoaderChecksumError(
                f"[setun.runtime.weight_loader] {path}: invalid section tag=0x{tag:04x} len={slen}."
            )
        payload = sec_stream[pay_start:pay_end]
        calc_scrc = _fnv1a_32(payload)
        if calc_scrc != scrc:
            raise WeightLoaderChecksumError(
                f"[setun.runtime.weight_loader] {path}: section 0x{tag:04x} payload FNV-1a-32 "
                f"mismatch (expected 0x{calc_scrc:08x}, got 0x{scrc:08x})."
            )
        sec_crcs[int(tag)] = int(scrc)
        off = pay_end

    if off != len(sec_stream):
        raise WeightLoaderChecksumError(
            f"[setun.runtime.weight_loader] {path}: "
            f"trailing unparsed bytes ({len(sec_stream) - off})."
        )

    return TTapeChecksumSummary(
        header_fnv1a_32=int(hdr_crc),
        artifact_id_fnv1a_64=int(artifact_id),
        section_fnv1a_32=sec_crcs,
        file_bytes=len(blob),
    )


def is_m1_ttape(ttape_path: Path | str) -> bool:
    """Inspect Section 0x0101 JSON metadata to detect a Track A M1 `.ttape` container."""
    path = Path(ttape_path)
    with path.open("rb") as fh:
        hdr = fh.read(HEADER_STRUCT.size)
        if len(hdr) < HEADER_STRUCT.size:
            return False
        magic, _, _, _, sec_count, _, _, _, _ = HEADER_STRUCT.unpack(hdr)
        if magic != MAGIC:
            return False
        for _ in range(sec_count):
            sh = fh.read(SECTION_HEADER_STRUCT.size)
            if len(sh) < SECTION_HEADER_STRUCT.size:
                return False
            tag, _, slen, _ = SECTION_HEADER_STRUCT.unpack(sh)
            if tag == 0x0004:
                m_buf = fh.read(slen)
                m_off = 0
                m_fields: list[bytes] = []
                for _ in range(5):
                    (flen,) = struct.unpack_from("<H", m_buf, m_off)
                    m_off += 2
                    m_fields.append(m_buf[m_off : m_off + flen])
                    m_off += flen
                qp = json.loads(m_fields[3].decode("utf-8"))
                return "config" not in qp
            fh.seek(slen, 1)
    return False


def load_any_ttape_model(ttape_path: Path | str) -> M0Model | M1Model:
    """Load either an M1Model (`setun.m1.v1`) or an M0Model from `ttape_path`."""
    path = Path(ttape_path)
    return load_m1_model(path) if is_m1_ttape(path) else load_m0_model(path)


def build_m0_ddr_arena(
    model: M0Model | M1Model,
    *,
    base_addr: int = 0x4000_0000,
    max_ram_bytes: int | None = None,
) -> DDRWeightArena:
    """Pack all M0 projections into a deterministic 16-byte-aligned DDR arena."""
    if (base_addr & 0xF) != 0:
        raise ValueError(
            f"[setun.runtime.weight_loader] base_addr 0x{base_addr:08x} must be 16-byte aligned."
        )

    buf = bytearray()
    projections: dict[str, StagedProjection] = {}
    max_k_pad = 0
    max_n_rows = 0

    for l_idx, layer in enumerate(model.layers):
        for proj_name in PROJ_NAMES:
            proj: PackedTernaryTensor = getattr(layer, proj_name)
            w_raw = np.ascontiguousarray(proj.packed_trits, dtype=np.uint8).tobytes()
            s_raw = np.ascontiguousarray(proj.scales, dtype="<u2").tobytes()

            w_off = _align16(len(buf))
            if w_off > len(buf):
                buf.extend(b"\x00" * (w_off - len(buf)))
            buf.extend(w_raw)

            s_off = _align16(len(buf))
            if s_off > len(buf):
                buf.extend(b"\x00" * (s_off - len(buf)))
            buf.extend(s_raw)

            end_off = _align16(len(buf))
            if end_off > len(buf):
                buf.extend(b"\x00" * (end_off - len(buf)))

            key = f"layers.{l_idx}.{proj_name}"
            projections[key] = StagedProjection(
                name=key,
                w_addr=base_addr + w_off,
                w_bytes=len(w_raw),
                w_fnv1a_32=_fnv1a_32(w_raw),
                s_addr=base_addr + s_off,
                s_bytes=len(s_raw),
                s_fnv1a_32=_fnv1a_32(s_raw),
                proj=proj,
            )

            n_groups = (proj.n_cols + proj.group_size - 1) // proj.group_size
            max_k_pad = max(max_k_pad, n_groups * proj.group_size)
            max_n_rows = max(max_n_rows, proj.n_rows)

    cursor = base_addr + len(buf)
    act_addr = _align16(cursor)
    out_addr = _align16(act_addr + max_k_pad)
    end_addr = _align16(out_addr + max_n_rows * 4)
    total_footprint = end_addr - base_addr

    if max_ram_bytes is not None and total_footprint > max_ram_bytes:
        raise ValueError(
            f"[setun.runtime.weight_loader] M0 arena ({total_footprint} B) exceeds "
            f"main_ram_size ({max_ram_bytes} B)."
        )

    arena_bytes = bytes(buf)
    return DDRWeightArena(
        model_name=str(getattr(model.config, "name", getattr(model.config, "model_type", "m1"))),
        base_addr=base_addr,
        arena_bytes=arena_bytes,
        arena_fnv1a_32=_fnv1a_32(arena_bytes),
        arena_fnv1a_64=_fnv1a_64(arena_bytes),
        act_addr=act_addr,
        out_addr=out_addr,
        total_footprint_bytes=total_footprint,
        projections=projections,
    )


def _localize_ddr_mismatch(arena: DDRWeightArena, readback: bytes) -> str:
    for key, sp in arena.projections.items():
        w_rel = sp.w_addr - arena.base_addr
        got_w = readback[w_rel : w_rel + sp.w_bytes]
        if _fnv1a_32(got_w) != sp.w_fnv1a_32:
            exp_w = arena.arena_bytes[w_rel : w_rel + sp.w_bytes]
            bad_idx = next(i for i, (a, b) in enumerate(zip(exp_w, got_w, strict=False)) if a != b)
            return f"{key}.weights @ 0x{sp.w_addr + bad_idx:08x}"
        s_rel = sp.s_addr - arena.base_addr
        got_s = readback[s_rel : s_rel + sp.s_bytes]
        if _fnv1a_32(got_s) != sp.s_fnv1a_32:
            exp_s = arena.arena_bytes[s_rel : s_rel + sp.s_bytes]
            bad_idx = next(i for i, (a, b) in enumerate(zip(exp_s, got_s, strict=False)) if a != b)
            return f"{key}.scales @ 0x{sp.s_addr + bad_idx:08x}"
    return f"padding @ 0x{arena.base_addr:08x}"


def stage_m0_model_to_ddr(
    model: M0Model | M1Model,
    driver: AccelDriver,
    *,
    verify: bool = False,
    container_crc: TTapeChecksumSummary | None = None,
) -> WeightLoadReport:
    """Pack and DMA-write M0 weights into `driver.main_ram_base` with optional FNV-1a readback."""
    arena = build_m0_ddr_arena(
        model,
        base_addr=driver.main_ram_base,
        max_ram_bytes=driver.main_ram_size,
    )
    n_bytes = len(arena.arena_bytes)

    t0 = time.perf_counter()
    driver.dma_write(arena.base_addr, arena.arena_bytes)
    write_s = max(time.perf_counter() - t0, 1e-9)
    write_mb_s = (n_bytes / 1e6) / write_s

    verify_s = 0.0
    verify_mb_s = 0.0
    if verify:
        t1 = time.perf_counter()
        readback = driver.dma_read(arena.base_addr, n_bytes)
        verify_s = max(time.perf_counter() - t1, 1e-9)
        verify_mb_s = (n_bytes / 1e6) / verify_s
        rb_crc32 = _fnv1a_32(readback)
        rb_crc64 = _fnv1a_64(readback)
        if rb_crc32 != arena.arena_fnv1a_32 or rb_crc64 != arena.arena_fnv1a_64:
            loc = _localize_ddr_mismatch(arena, readback)
            raise WeightLoaderChecksumError(
                f"[setun.runtime.weight_loader] DDR readback FNV-1a mismatch at {loc}: "
                f"expected fnv1a32=0x{arena.arena_fnv1a_32:08x} / "
                f"fnv1a64=0x{arena.arena_fnv1a_64:016x}, "
                f"got 0x{rb_crc32:08x} / 0x{rb_crc64:016x}."
            )

    return WeightLoadReport(
        model_name=arena.model_name,
        base_addr=arena.base_addr,
        arena_size_bytes=n_bytes,
        total_footprint_bytes=arena.total_footprint_bytes,
        act_addr=arena.act_addr,
        out_addr=arena.out_addr,
        header_fnv1a_32=container_crc.header_fnv1a_32 if container_crc else None,
        artifact_id_fnv1a_64=container_crc.artifact_id_fnv1a_64 if container_crc else None,
        arena_fnv1a_32=arena.arena_fnv1a_32,
        arena_fnv1a_64=arena.arena_fnv1a_64,
        verified=verify,
        write_elapsed_s=round(write_s, 6),
        write_mb_per_sec=round(write_mb_s, 4),
        verify_elapsed_s=round(verify_s, 6),
        verify_mb_per_sec=round(verify_mb_s, 4),
        projections=arena.projections,
    )


def load_ttape_to_ddr(
    ttape_path: Path | str,
    driver: AccelDriver,
    *,
    verify: bool = True,
) -> WeightLoadReport:
    """Verify .ttape FNV-1a checksums, stream weights to board DDR, and verify DDR readback."""
    path = Path(ttape_path)
    crc = verify_ttape_container(path)
    model = load_any_ttape_model(path)
    return stage_m0_model_to_ddr(model, driver, verify=verify, container_crc=crc)


def verify_ttape_sd_image(bin_path: Path | str, manifest_path: Path | str) -> dict[str, object]:
    """Verify an exported SD-card .ddr.bin raw image against its JSON FNV-1a manifest."""
    b_path = Path(bin_path)
    m_path = Path(manifest_path)
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    raw = b_path.read_bytes()

    exp_len = int(manifest["arena_size_bytes"])
    exp_c32 = int(str(manifest["arena_fnv1a_32"]), 16)
    exp_c64 = int(str(manifest["arena_fnv1a_64"]), 16)
    got_c32 = _fnv1a_32(raw)
    got_c64 = _fnv1a_64(raw)

    if len(raw) != exp_len or got_c32 != exp_c32 or got_c64 != exp_c64:
        raise WeightLoaderChecksumError(
            f"[setun.runtime.weight_loader] SD image {b_path} failed FNV-1a verification: "
            f"len={len(raw)} (expected {exp_len}), "
            f"fnv1a32=0x{got_c32:08x} (expected 0x{exp_c32:08x}), "
            f"fnv1a64=0x{got_c64:016x} (expected 0x{exp_c64:016x})."
        )
    return manifest


def export_ttape_sd_image(
    ttape_path: Path | str,
    out_dir: Path | str,
    *,
    base_addr: int = 0x4000_0000,
    max_ram_bytes: int | None = None,
) -> SDImageExportReport:
    """Export a .ttape container into a raw contiguous SD-card DDR image + JSON manifest."""
    src = Path(ttape_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    crc = verify_ttape_container(src)
    model = load_any_ttape_model(src)
    arena = build_m0_ddr_arena(model, base_addr=base_addr, max_ram_bytes=max_ram_bytes)

    bin_path = out / f"{src.stem}.ddr.bin"
    manifest_path = out / f"{src.stem}.ddr.json"
    fatload_cmd = f"fatload mmc 0:1 0x{base_addr:08x} {bin_path.name}"

    bin_path.write_bytes(arena.arena_bytes)
    manifest = {
        "schema": "setun.ddr_arena.v1",
        "model_name": arena.model_name,
        "source_ttape": src.name,
        "base_addr": f"0x{arena.base_addr:08x}",
        "arena_size_bytes": len(arena.arena_bytes),
        "total_footprint_bytes": arena.total_footprint_bytes,
        "act_addr": f"0x{arena.act_addr:08x}",
        "out_addr": f"0x{arena.out_addr:08x}",
        "header_fnv1a_32": f"0x{crc.header_fnv1a_32:08x}",
        "artifact_id_fnv1a_64": f"0x{crc.artifact_id_fnv1a_64:016x}",
        "arena_fnv1a_32": f"0x{arena.arena_fnv1a_32:08x}",
        "arena_fnv1a_64": f"0x{arena.arena_fnv1a_64:016x}",
        "uboot_fatload_cmd": fatload_cmd,
        "projections": {
            k: {
                "w_addr": f"0x{v.w_addr:08x}",
                "w_bytes": v.w_bytes,
                "w_fnv1a_32": f"0x{v.w_fnv1a_32:08x}",
                "s_addr": f"0x{v.s_addr:08x}",
                "s_bytes": v.s_bytes,
                "s_fnv1a_32": f"0x{v.s_fnv1a_32:08x}",
            }
            for k, v in arena.projections.items()
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify_ttape_sd_image(bin_path, manifest_path)

    elapsed = max(time.perf_counter() - t0, 1e-9)
    mb_s = (len(arena.arena_bytes) / 1e6) / elapsed
    return SDImageExportReport(
        bin_path=bin_path,
        manifest_path=manifest_path,
        arena_size_bytes=len(arena.arena_bytes),
        header_fnv1a_32=crc.header_fnv1a_32,
        artifact_id_fnv1a_64=crc.artifact_id_fnv1a_64,
        arena_fnv1a_32=arena.arena_fnv1a_32,
        arena_fnv1a_64=arena.arena_fnv1a_64,
        elapsed_s=round(elapsed, 6),
        mb_per_sec=round(mb_s, 4),
        uboot_fatload_cmd=fatload_cmd,
    )


def report_from_ddr_manifest(
    model: M0Model | M1Model,
    manifest_path: Path | str,
) -> tuple[WeightLoadReport, Path | None]:
    """Build a WeightLoadReport from a preloaded SD/DDR `.ddr.json` manifest without DMA writes."""
    m_path = Path(manifest_path)
    bin_candidate = m_path.with_suffix(".bin")
    if bin_candidate.exists():
        manifest = verify_ttape_sd_image(bin_candidate, m_path)
        bin_out: Path | None = bin_candidate
    else:
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        bin_out = None

    proj_map = manifest["projections"]
    assert isinstance(proj_map, dict)
    staged: dict[str, StagedProjection] = {}
    for l_idx, layer in enumerate(model.layers):
        for p_name in PROJ_NAMES:
            key = f"layers.{l_idx}.{p_name}"
            entry = proj_map[key]
            staged[key] = StagedProjection(
                name=key,
                w_addr=int(str(entry["w_addr"]), 16),
                w_bytes=int(entry["w_bytes"]),
                w_fnv1a_32=int(str(entry["w_fnv1a_32"]), 16),
                s_addr=int(str(entry["s_addr"]), 16),
                s_bytes=int(entry["s_bytes"]),
                s_fnv1a_32=int(str(entry["s_fnv1a_32"]), 16),
                proj=getattr(layer, p_name),
            )

    report = WeightLoadReport(
        model_name=str(manifest["model_name"]),
        base_addr=int(str(manifest["base_addr"]), 16),
        arena_size_bytes=int(manifest["arena_size_bytes"]),
        total_footprint_bytes=int(manifest["total_footprint_bytes"]),
        act_addr=int(str(manifest["act_addr"]), 16),
        out_addr=int(str(manifest["out_addr"]), 16),
        header_fnv1a_32=int(str(manifest["header_fnv1a_32"]), 16),
        artifact_id_fnv1a_64=int(str(manifest["artifact_id_fnv1a_64"]), 16),
        arena_fnv1a_32=int(str(manifest["arena_fnv1a_32"]), 16),
        arena_fnv1a_64=int(str(manifest["arena_fnv1a_64"]), 16),
        verified=bin_out is not None,
        write_elapsed_s=0.0,
        write_mb_per_sec=0.0,
        verify_elapsed_s=0.0,
        verify_mb_per_sec=0.0,
        projections=staged,
    )
    return report, bin_out
