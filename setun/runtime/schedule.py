"""Precompiled static DDR GEMV launch schedules for M1 hybrid decoding (Task 8.1b)."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

from setun.ref.format import PackedTernaryTensor, _fnv1a_64
from setun.ref.m1 import M1Model
from setun.runtime.weight_loader import WeightLoadReport

SCHEDULE_FORMAT_VERSION = "setun.schedule.v1"


@dataclass(frozen=True)
class TileLaunchDescriptor:
    """Precomputed CSR register payload for one row-chunk TernaryAccel launch."""

    num_rows: int
    k_cols: int
    group_size: int
    shift: int
    weight_addr: int
    scale_addr: int
    out_addr: int


@dataclass(frozen=True)
class ProjectionSchedule:
    """Precomputed tile descriptors and DMA bounds for one M1 projection matrix."""

    layer_idx: int
    proj_name: str
    n_rows: int
    k_cols: int
    k_pad: int
    out_addr: int
    out_bytes: int
    tiles: tuple[TileLaunchDescriptor, ...]


@dataclass(frozen=True)
class M1LaunchSchedule:
    """Checksummed static execution schedule bound to a specific M1 DDR arena."""

    format_version: str
    model_type: str
    n_layers: int
    base_addr: int
    act_addr: int
    out_addr: int
    hw_max_rows: int | None
    arena_fnv1a_64: int
    schedule_fnv1a_64: int
    projections: dict[tuple[int, str], ProjectionSchedule]


def _canonical_schedule_body(
    *,
    format_version: str,
    model_type: str,
    n_layers: int,
    base_addr: int,
    act_addr: int,
    out_addr: int,
    hw_max_rows: int | None,
    arena_fnv1a_64: int,
    proj_list: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "format_version": format_version,
        "model_type": model_type,
        "n_layers": n_layers,
        "base_addr": base_addr,
        "act_addr": act_addr,
        "out_addr": out_addr,
        "hw_max_rows": hw_max_rows,
        "arena_fnv1a_64": f"0x{arena_fnv1a_64:016x}",
        "projections": proj_list,
    }


def _compute_schedule_hash(body: dict[str, object]) -> int:
    canonical_bytes = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _fnv1a_64(canonical_bytes)


def compile_m1_schedule(
    model: M1Model,
    report: WeightLoadReport,
    *,
    hw_max_rows: int | None = None,
) -> M1LaunchSchedule:
    """Compile static tile launch descriptors for all staged layers in `model`."""
    projections: dict[tuple[int, str], ProjectionSchedule] = {}
    proj_json_list: list[dict[str, object]] = []

    for layer_idx, layer in enumerate(model.layers):
        for fld in dataclasses.fields(layer):
            packed = getattr(layer, fld.name)
            if not isinstance(packed, PackedTernaryTensor):
                continue
            proj_name = fld.name
            slot = report.projections[f"layers.{layer_idx}.{proj_name}"]
            n_groups = (packed.n_cols + packed.group_size - 1) // packed.group_size
            k_pad = n_groups * packed.group_size
            row_limit = packed.n_rows if hw_max_rows is None else hw_max_rows
            chunk_rows = max(16, (row_limit // 16) * 16) if row_limit >= 16 else max(1, row_limit)
            row_w_bytes = slot.w_bytes // packed.n_rows
            row_s_bytes = slot.s_bytes // packed.n_rows

            tiles: list[TileLaunchDescriptor] = []
            for r0 in range(0, packed.n_rows, chunk_rows):
                r_cnt = min(chunk_rows, packed.n_rows - r0)
                tiles.append(
                    TileLaunchDescriptor(
                        num_rows=r_cnt,
                        k_cols=packed.n_cols,
                        group_size=packed.group_size,
                        shift=packed.shift,
                        weight_addr=slot.w_addr + r0 * row_w_bytes,
                        scale_addr=slot.s_addr + r0 * row_s_bytes,
                        out_addr=report.out_addr + r0 * 4,
                    )
                )

            psched = ProjectionSchedule(
                layer_idx=layer_idx,
                proj_name=proj_name,
                n_rows=packed.n_rows,
                k_cols=packed.n_cols,
                k_pad=k_pad,
                out_addr=report.out_addr,
                out_bytes=packed.n_rows * 4,
                tiles=tuple(tiles),
            )
            projections[(layer_idx, proj_name)] = psched
            proj_json_list.append(
                {
                    "layer_idx": layer_idx,
                    "proj_name": proj_name,
                    "n_rows": psched.n_rows,
                    "k_cols": psched.k_cols,
                    "k_pad": psched.k_pad,
                    "out_addr": psched.out_addr,
                    "out_bytes": psched.out_bytes,
                    "tiles": [dataclasses.asdict(t) for t in tiles],
                }
            )

    body = _canonical_schedule_body(
        format_version=SCHEDULE_FORMAT_VERSION,
        model_type=model.config.model_type,
        n_layers=len(model.layers),
        base_addr=report.base_addr,
        act_addr=report.act_addr,
        out_addr=report.out_addr,
        hw_max_rows=hw_max_rows,
        arena_fnv1a_64=report.arena_fnv1a_64,
        proj_list=proj_json_list,
    )
    sched_hash = _compute_schedule_hash(body)
    return M1LaunchSchedule(
        format_version=SCHEDULE_FORMAT_VERSION,
        model_type=model.config.model_type,
        n_layers=len(model.layers),
        base_addr=report.base_addr,
        act_addr=report.act_addr,
        out_addr=report.out_addr,
        hw_max_rows=hw_max_rows,
        arena_fnv1a_64=report.arena_fnv1a_64,
        schedule_fnv1a_64=sched_hash,
        projections=projections,
    )


def save_m1_schedule(schedule: M1LaunchSchedule, path: Path | str) -> Path:
    """Serialize `schedule` to deterministic JSON with embedded FNV-1a-64 digest."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    proj_list = [
        {
            "layer_idx": p.layer_idx,
            "proj_name": p.proj_name,
            "n_rows": p.n_rows,
            "k_cols": p.k_cols,
            "k_pad": p.k_pad,
            "out_addr": p.out_addr,
            "out_bytes": p.out_bytes,
            "tiles": [dataclasses.asdict(t) for t in p.tiles],
        }
        for p in schedule.projections.values()
    ]
    body = _canonical_schedule_body(
        format_version=schedule.format_version,
        model_type=schedule.model_type,
        n_layers=schedule.n_layers,
        base_addr=schedule.base_addr,
        act_addr=schedule.act_addr,
        out_addr=schedule.out_addr,
        hw_max_rows=schedule.hw_max_rows,
        arena_fnv1a_64=schedule.arena_fnv1a_64,
        proj_list=proj_list,
    )
    doc = dict(body)
    doc["schedule_fnv1a_64"] = f"0x{schedule.schedule_fnv1a_64:016x}"
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return out


def load_m1_schedule(path: Path | str) -> M1LaunchSchedule:
    """Load and checksum-verify an `M1LaunchSchedule` JSON artifact."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    ver = raw.get("format_version")
    if ver != SCHEDULE_FORMAT_VERSION:
        raise ValueError(
            f"[setun.runtime.schedule] Unsupported schedule version {ver!r}; "
            f"expected {SCHEDULE_FORMAT_VERSION!r}."
        )
    arena_crc = int(str(raw["arena_fnv1a_64"]), 16)
    claimed_crc = int(str(raw["schedule_fnv1a_64"]), 16)
    proj_list = list(raw["projections"])
    body = _canonical_schedule_body(
        format_version=ver,
        model_type=str(raw["model_type"]),
        n_layers=int(raw["n_layers"]),
        base_addr=int(raw["base_addr"]),
        act_addr=int(raw["act_addr"]),
        out_addr=int(raw["out_addr"]),
        hw_max_rows=None if raw["hw_max_rows"] is None else int(raw["hw_max_rows"]),
        arena_fnv1a_64=arena_crc,
        proj_list=proj_list,
    )
    actual_crc = _compute_schedule_hash(body)
    if actual_crc != claimed_crc:
        raise ValueError(
            f"[setun.runtime.schedule] Schedule FNV-1a-64 mismatch in {path}: "
            f"expected 0x{claimed_crc:016x}, computed 0x{actual_crc:016x}."
        )

    projections: dict[tuple[int, str], ProjectionSchedule] = {}
    for entry in proj_list:
        l_idx = int(entry["layer_idx"])
        p_name = str(entry["proj_name"])
        tiles = tuple(
            TileLaunchDescriptor(
                num_rows=int(t["num_rows"]),
                k_cols=int(t["k_cols"]),
                group_size=int(t["group_size"]),
                shift=int(t["shift"]),
                weight_addr=int(t["weight_addr"]),
                scale_addr=int(t["scale_addr"]),
                out_addr=int(t["out_addr"]),
            )
            for t in entry["tiles"]
        )
        projections[(l_idx, p_name)] = ProjectionSchedule(
            layer_idx=l_idx,
            proj_name=p_name,
            n_rows=int(entry["n_rows"]),
            k_cols=int(entry["k_cols"]),
            k_pad=int(entry["k_pad"]),
            out_addr=int(entry["out_addr"]),
            out_bytes=int(entry["out_bytes"]),
            tiles=tiles,
        )

    return M1LaunchSchedule(
        format_version=ver,
        model_type=str(raw["model_type"]),
        n_layers=int(raw["n_layers"]),
        base_addr=int(raw["base_addr"]),
        act_addr=int(raw["act_addr"]),
        out_addr=int(raw["out_addr"]),
        hw_max_rows=None if raw["hw_max_rows"] is None else int(raw["hw_max_rows"]),
        arena_fnv1a_64=arena_crc,
        schedule_fnv1a_64=claimed_crc,
        projections=projections,
    )


def validate_schedule_against_report(
    schedule: M1LaunchSchedule,
    model: M1Model,
    report: WeightLoadReport,
) -> None:
    """Verify `schedule` matches the active `model` layer count and DDR `arena_fnv1a_64`."""
    if schedule.n_layers != len(model.layers):
        raise ValueError(
            f"[setun.runtime.schedule] Schedule n_layers={schedule.n_layers} does not match "
            f"active model layers={len(model.layers)}."
        )
    if schedule.arena_fnv1a_64 != report.arena_fnv1a_64 or schedule.base_addr != report.base_addr:
        raise ValueError(
            "[setun.runtime.schedule] Schedule DDR arena hash or base_addr does not match "
            f"staged arena (sched=0x{schedule.arena_fnv1a_64:016x}@0x{schedule.base_addr:08x}, "
            f"staged=0x{report.arena_fnv1a_64:016x}@0x{report.base_addr:08x})."
        )
