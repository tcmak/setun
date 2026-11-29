"""TDD unit tests for Track A Task 1.7: Golden per-op vector exporter & SHA-256 manifest."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest


def test_export_vectors_byte_identical_regeneration_and_hex_format(tmp_path: Path) -> None:
    """Verify two separate exports produce byte-identical .npz/.hex files & valid manifest."""
    from scripts.export_vectors import (
        MAX_COMMITTED_BYTES,
        export_golden_vectors,
        verify_vectors_manifest,
    )
    from scripts.export_vectors import (
        main as vec_main,
    )

    dir_a = tmp_path / "vec_a"
    dir_b = tmp_path / "vec_b"
    man_a = export_golden_vectors(dir_a, preset="ci")
    man_b = export_golden_vectors(dir_b, preset="ci")

    assert man_a == man_b
    assert 0 < int(man_a["total_bytes"]) < MAX_COMMITTED_BYTES

    # Every file (including .npz ZIP archives and .hex files) must match byte-for-byte
    files_a = sorted(p.relative_to(dir_a) for p in dir_a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(dir_b) for p in dir_b.rglob("*") if p.is_file())
    assert files_a == files_b
    for rel in files_a:
        assert (dir_a / rel).read_bytes() == (dir_b / rel).read_bytes()

    # Check required per-op families and non-empty hex lines
    expected_ops = {
        "ternary_dot",
        "tile_gemv_aligned",
        "tile_gemv_ragged",
        "requantize_int8",
        "quantize_dynamic_int8",
        "rmsnorm_subln",
        "rope_tables",
        "ffn_activations",
        "softmax_argmax",
        "m0_decode_step",
    }
    assert expected_ops <= set(man_a["cases"].keys())

    hex_files = list(dir_a.glob("*.hex"))
    assert len(hex_files) >= 10
    sample_lines = [ln for ln in hex_files[0].read_text("utf-8").splitlines() if ln.strip()]
    assert len(sample_lines) > 0
    int(sample_lines[0], 16)  # valid hexadecimal word

    # On-demand larger set (--preset large) via CLI + --verify CLI
    dir_large = tmp_path / "vec_large"
    assert vec_main(["--out-dir", str(dir_large), "--preset", "large"]) == 0
    assert vec_main(["--out-dir", str(dir_large), "--verify"]) == 0
    man_large = verify_vectors_manifest(dir_large)
    assert int(man_large["total_bytes"]) > int(man_a["total_bytes"])


def test_verify_vectors_manifest_detects_tampering_missing_and_budget(tmp_path: Path) -> None:
    """Verify fail-closed detection of byte corruption, missing files, and >20 MB budget."""
    from scripts.export_vectors import (
        VectorManifestError,
        export_golden_vectors,
        verify_vectors_manifest,
    )

    vdir = tmp_path / "vec"
    export_golden_vectors(vdir, preset="ci")
    verify_vectors_manifest(vdir)

    # 1. Single-byte corruption in a .hex vector file
    corrupt_dir = tmp_path / "corrupt"
    shutil.copytree(vdir, corrupt_dir)
    target_hex = sorted(corrupt_dir.glob("*.hex"))[0]
    raw = bytearray(target_hex.read_bytes())
    raw[0] ^= 0x01
    target_hex.write_bytes(bytes(raw))
    with pytest.raises(VectorManifestError, match="SHA-256 mismatch"):
        verify_vectors_manifest(corrupt_dir)

    # 2. Missing file referenced by manifest
    missing_dir = tmp_path / "missing"
    shutil.copytree(vdir, missing_dir)
    sorted(missing_dir.glob("*.npz"))[0].unlink()
    with pytest.raises(VectorManifestError, match="missing vector file"):
        verify_vectors_manifest(missing_dir)

    # 3. Budget ceiling violation
    with pytest.raises(VectorManifestError, match="exceeds budget"):
        verify_vectors_manifest(vdir, max_bytes=16)

    # 4. Invalid preset guard
    with pytest.raises(ValueError, match="preset"):
        export_golden_vectors(tmp_path / "bad_p", preset="invalid")


def test_committed_tests_vectors_manifest_and_makefile_target() -> None:
    """CI gate: committed tests/vectors/ manifest is valid, < 20 MB, and wired in Makefile."""
    from scripts.export_vectors import MAX_COMMITTED_BYTES, verify_vectors_manifest

    repo_vec = Path("tests/vectors")
    man = verify_vectors_manifest(repo_vec)
    assert int(man["total_bytes"]) < MAX_COMMITTED_BYTES

    # Spot-check committed tile_gemv_ragged .npz matches live ops.tile_gemv
    from setun.ref.ops import tile_gemv

    with np.load(repo_vec / "tile_gemv_ragged.npz") as data:
        expected = tile_gemv(
            data["weights"],
            data["activations"],
            data["scales"],
            group_size=int(data["group_size"][0]),
            lanes=int(data["lanes"][0]),
            rows=int(data["rows"][0]),
            shift=int(data["shift"][0]),
        )
        np.testing.assert_array_equal(data["output"], expected)

    makefile_txt = Path("Makefile").read_text("utf-8")
    assert "vectors:" in makefile_txt
