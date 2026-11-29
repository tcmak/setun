"""Task 1.7: Deterministic golden per-op vector exporter (.npz + .hex) & SHA-256 manifest."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from numpy.lib import format as np_format

from setun.ref.format import pack_trits_1d
from setun.ref.m0 import KVCache, forward_token, load_m0_model
from setun.ref.ops import (
    apply_rope_ref,
    build_rope_cache,
    greedy_argmax,
    quantize_dynamic_int8,
    relu2_glu_ref,
    requantize_vec_int8,
    rmsnorm_ref,
    softmax_ref,
    subln_ref,
    swiglu_ref,
    ternary_dot,
    tile_gemv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VECTORS_DIR = REPO_ROOT / "tests" / "vectors"
MAX_COMMITTED_BYTES = 20 * 1024 * 1024  # 20 MiB ceiling per Task 1.7
FIXED_ZIP_DT = (1980, 1, 1, 0, 0, 0)


class VectorManifestError(ValueError):
    """Raised when `tests/vectors/manifest.json` fails integrity or size verification."""


def _write_deterministic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a reproducible .npz archive with fixed ZIP timestamps and sorted entries."""
    raw_zip = io.BytesIO()
    with zipfile.ZipFile(raw_zip, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays.keys()):
            arr = np.asarray(arrays[key])
            dt = np.dtype(arr.dtype)
            le_dt = dt.newbyteorder("<") if dt.itemsize > 1 else dt
            contig = np.ascontiguousarray(arr, dtype=le_dt)
            npy_buf = io.BytesIO()
            np_format.write_array(npy_buf, contig, version=(1, 0), allow_pickle=False)
            zinfo = zipfile.ZipInfo(filename=f"{key}.npy", date_time=FIXED_ZIP_DT)
            zinfo.compress_type = zipfile.ZIP_STORED
            zf.writestr(zinfo, npy_buf.getvalue())
    path.write_bytes(raw_zip.getvalue())


def _write_hex_words(path: Path, arr: np.ndarray) -> None:
    """Write 1D flattened two's-complement / IEEE-754 hex words suitable for `$readmemh`."""
    flat = np.ascontiguousarray(arr).reshape(-1)
    nbytes = flat.dtype.itemsize
    u_dtype = {1: "<u1", 2: "<u2", 4: "<u4", 8: "<u8"}[nbytes]
    words = flat.view(u_dtype)
    hex_w = nbytes * 2
    lines = [f"{int(w):0{hex_w}x}" for w in words]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_golden_vectors(
    out_dir: Path | str = DEFAULT_VECTORS_DIR,
    *,
    preset: str = "ci",
    seed: int = 1958,
) -> dict[str, object]:
    """Generate deterministic per-op `.npz` and `.hex` vectors + `manifest.json`."""
    if preset not in ("ci", "large"):
        raise ValueError(f"[export_vectors] preset must be 'ci' or 'large', got {preset!r}.")

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for old_f in dest.iterdir():
        if old_f.is_file() and old_f.name != "ref_tokens.json":
            old_f.unlink()

    rng = np.random.default_rng(seed)
    scale_mult = 1 if preset == "ci" else 4
    cases: dict[str, list[str]] = {}

    def _rec(case_name: str, fname: str) -> Path:
        cases.setdefault(case_name, []).append(fname)
        return dest / fname

    # 1. ternary_dot (directed extremal + seeded random across L=64)
    n_td = 8 * scale_mult
    td_trits = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(n_td, 64))
    td_act = rng.integers(-128, 128, size=(n_td, 64), dtype=np.int8)
    td_trits[0] = 1
    td_trits[1] = -1
    td_trits[2] = 0
    td_act[1] = -128  # extremal -(-128) = +128 lane negation check
    td_out = np.array([ternary_dot(td_trits[i], td_act[i]) for i in range(n_td)], dtype=np.int32)
    _write_deterministic_npz(
        _rec("ternary_dot", "ternary_dot.npz"),
        {"trits": td_trits, "activations": td_act, "output": td_out},
    )
    _write_hex_words(_rec("ternary_dot", "ternary_dot_trits.hex"), pack_trits_1d(td_trits))
    _write_hex_words(_rec("ternary_dot", "ternary_dot_act.hex"), td_act)
    _write_hex_words(_rec("ternary_dot", "ternary_dot_out.hex"), td_out)

    # 2. tile_gemv_aligned
    na, ka, ga = 8 * scale_mult, 128 * scale_mult, 64
    wa = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(na, ka))
    xa = rng.integers(-128, 128, size=(ka,), dtype=np.int8)
    sa = rng.integers(1, 512, size=(na, ka // ga), dtype=np.uint16)
    ya = tile_gemv(wa, xa, sa, group_size=ga, lanes=64, rows=4, shift=3).astype(np.int32)
    _write_deterministic_npz(
        _rec("tile_gemv_aligned", "tile_gemv_aligned.npz"),
        {"weights": wa, "activations": xa, "scales": sa, "output": ya},
    )
    _write_hex_words(_rec("tile_gemv_aligned", "tile_gemv_aligned_trits.hex"), pack_trits_1d(wa))
    _write_hex_words(_rec("tile_gemv_aligned", "tile_gemv_aligned_out.hex"), ya)

    # 3. tile_gemv_ragged (N % R != 0 and K % G != 0)
    nr, kr, gr, lr = (7, 100, 64, 16) if preset == "ci" else (19, 200, 64, 16)
    wr = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(nr, kr))
    xr = rng.integers(-128, 128, size=(kr,), dtype=np.int8)
    sr = rng.integers(1, 512, size=(nr, (kr + gr - 1) // gr), dtype=np.uint16)
    yr = tile_gemv(wr, xr, sr, group_size=gr, lanes=lr, rows=4, shift=2)
    _write_deterministic_npz(
        _rec("tile_gemv_ragged", "tile_gemv_ragged.npz"),
        {
            "weights": wr,
            "activations": xr,
            "scales": sr,
            "group_size": np.array([gr], dtype=np.int32),
            "lanes": np.array([lr], dtype=np.int32),
            "rows": np.array([4], dtype=np.int32),
            "shift": np.array([2], dtype=np.int32),
            "output": yr,
        },
    )
    _write_hex_words(_rec("tile_gemv_ragged", "tile_gemv_ragged_out.hex"), yr.astype(np.int32))

    # 4. requantize_int8
    rq_in = np.array([-50000, -2048, -16, -8, 0, 8, 16, 2032, 50000], dtype=np.int64)
    rq_out, rq_sat = requantize_vec_int8(rq_in, scale_u16=1, shift=4, symmetric=False)
    _write_deterministic_npz(
        _rec("requantize_int8", "requantize_int8.npz"),
        {"inputs": rq_in, "output": rq_out, "saturated": rq_sat.astype(np.uint8)},
    )
    _write_hex_words(_rec("requantize_int8", "requantize_int8_out.hex"), rq_out)

    # 5. quantize_dynamic_int8 (ties, zero, normal)
    qd_x = rng.standard_normal(64 * scale_mult, dtype=np.float32) * 3.0
    qd_x[0], qd_x[1] = 6.35, -6.35
    qd_q, qd_s = quantize_dynamic_int8(qd_x, symmetric=True)
    _write_deterministic_npz(
        _rec("quantize_dynamic_int8", "quantize_dynamic_int8.npz"),
        {"input": qd_x, "q_int8": qd_q, "scale": np.array([qd_s], dtype=np.float32)},
    )
    _write_hex_words(_rec("quantize_dynamic_int8", "quantize_dynamic_int8_out.hex"), qd_q)

    # 6. rmsnorm_subln
    rn_x = rng.standard_normal((4 * scale_mult, 64), dtype=np.float32) * 2.0
    rn_w = rng.uniform(0.5, 1.5, size=(64,)).astype(np.float32)
    rn_fp = rmsnorm_ref(rn_x, rn_w, eps=1e-5, mode="fp32")
    rn_nr = subln_ref(rn_x, rn_w, eps=1e-5, mode="q16_nr")
    _write_deterministic_npz(
        _rec("rmsnorm_subln", "rmsnorm_subln.npz"),
        {"x": rn_x, "weight": rn_w, "out_fp32": rn_fp, "out_q16_nr": rn_nr},
    )
    _write_hex_words(_rec("rmsnorm_subln", "rmsnorm_subln_q16.hex"), rn_nr)

    # 7. rope_tables
    seq_r, hd_r = 16 * scale_mult, 16
    cos_q, sin_q = build_rope_cache(seq_r, hd_r, theta=10000.0, dtype="q15")
    q_in = rng.standard_normal((4, hd_r), dtype=np.float32)
    q_rot = apply_rope_ref(q_in, cos_q, sin_q, pos=7)
    _write_deterministic_npz(
        _rec("rope_tables", "rope_tables.npz"),
        {"cos_q15": cos_q, "sin_q15": sin_q, "q_in": q_in, "q_rot": q_rot},
    )
    _write_hex_words(_rec("rope_tables", "rope_tables_cos_q15.hex"), cos_q)

    # 8. ffn_activations
    gate = rng.standard_normal(64 * scale_mult, dtype=np.float32) * 4.0
    gate[0] = -1000.0
    up = rng.standard_normal(64 * scale_mult, dtype=np.float32) * 2.0
    sw_out = swiglu_ref(gate, up)
    r2_out = relu2_glu_ref(gate, up)
    _write_deterministic_npz(
        _rec("ffn_activations", "ffn_activations.npz"),
        {"gate": gate, "up": up, "swiglu": sw_out, "relu2_glu": r2_out},
    )
    _write_hex_words(_rec("ffn_activations", "ffn_activations_swiglu.hex"), sw_out)

    # 9. softmax_argmax
    lg = rng.standard_normal(64 * scale_mult, dtype=np.float32) * 5.0
    lg[3], lg[9] = 50.0, 50.0
    sm_fp = softmax_ref(lg, mode="fp32")
    sm_fx = softmax_ref(lg, mode="fixed_q16")
    top_id = greedy_argmax(lg)
    _write_deterministic_npz(
        _rec("softmax_argmax", "softmax_argmax.npz"),
        {
            "logits": lg,
            "probs_fp32": sm_fp,
            "probs_fixed_q16": sm_fx,
            "argmax_id": np.array([top_id], dtype=np.int32),
        },
    )
    _write_hex_words(_rec("softmax_argmax", "softmax_argmax_q16.hex"), sm_fx)

    # 10. m0_decode_step
    m0 = load_m0_model(REPO_ROOT / "models" / "m0_toy.ttape")
    m0_logits, m0_hid = forward_token(m0, 1, 0, KVCache.empty(m0.config), mode="integer")
    _write_deterministic_npz(
        _rec("m0_decode_step", "m0_decode_step.npz"),
        {"logits": m0_logits, "final_hidden": m0_hid},
    )
    _write_hex_words(_rec("m0_decode_step", "m0_decode_step_logits.hex"), m0_logits)

    file_entries: dict[str, dict[str, object]] = {}
    total_bytes = 0
    for fpath in sorted(dest.iterdir()):
        if not fpath.is_file() or fpath.name in ("manifest.json", "ref_tokens.json"):
            continue
        raw = fpath.read_bytes()
        total_bytes += len(raw)
        file_entries[fpath.name] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    manifest: dict[str, object] = {
        "schema": "setun-vectors-v1",
        "preset": preset,
        "seed": seed,
        "total_bytes": total_bytes,
        "max_committed_bytes": MAX_COMMITTED_BYTES,
        "cases": {k: sorted(v) for k, v in sorted(cases.items())},
        "files": file_entries,
    }
    (dest / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def verify_vectors_manifest(
    vectors_dir: Path | str = DEFAULT_VECTORS_DIR,
    *,
    max_bytes: int = MAX_COMMITTED_BYTES,
) -> dict[str, object]:
    """Verify SHA-256 checksums, completeness, and size ceiling of `manifest.json`."""
    vdir = Path(vectors_dir)
    mpath = vdir / "manifest.json"
    if not mpath.exists():
        raise VectorManifestError(f"[export_vectors] missing manifest: {mpath}")

    man = json.loads(mpath.read_text(encoding="utf-8"))
    files_map: dict[str, dict[str, object]] = man["files"]
    total = 0

    for fname, meta in sorted(files_map.items()):
        fpath = vdir / fname
        if not fpath.exists():
            raise VectorManifestError(f"[export_vectors] missing vector file: {fname}")
        raw = fpath.read_bytes()
        got_sha = hashlib.sha256(raw).hexdigest()
        if got_sha != meta["sha256"] or len(raw) != int(meta["bytes"]):
            raise VectorManifestError(
                f"[export_vectors] SHA-256 mismatch for {fname}: "
                f"expected {meta['sha256']}, got {got_sha}"
            )
        total += len(raw)

    if total > max_bytes:
        raise VectorManifestError(
            f"[export_vectors] total vector size ({total} B) exceeds budget ({max_bytes} B)."
        )
    return man


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export or verify Setun golden per-op test vectors.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_VECTORS_DIR)
    p.add_argument("--preset", choices=("ci", "large"), default="ci")
    p.add_argument("--verify", action="store_true", help="Verify manifest.json instead of writing")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify:
        man = verify_vectors_manifest(args.out_dir)
        print(
            f"[export_vectors] OK: verified {len(man['files'])} files "
            f"({man['total_bytes']:,} bytes)"
        )
        return 0
    man = export_golden_vectors(args.out_dir, preset=args.preset)
    print(
        f"[export_vectors] wrote {len(man['files'])} files "
        f"({man['total_bytes']:,} bytes, preset={args.preset})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
