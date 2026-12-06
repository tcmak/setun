"""Task 8.1c tests: zero-parse mmap edge ABI (.sched.bin, .weights.bin, setun_abi.h)."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from setun.cli import main as cli_main
from setun.ref.m1 import load_m1_model
from setun.runtime import export_m1_edge_bundle, verify_and_inspect_edge_bundle
from setun.runtime.edge_abi import (
    SCHED_HEADER_STRUCT,
    TENSOR_ENTRY_STRUCT,
    WEIGHTS_HEADER_STRUCT,
    _pack_fixed_ascii,
)
from tests.unit.test_cli_m1_7_4 import _make_utf8_test_tokenizer
from tests.unit.test_m1_runner import _build_test_m1_ttape


def _make_unigram_tokenizer(path: Path) -> Path:
    doc = {
        "model": {
            "type": "Unigram",
            "vocab": [["<unk>", 0.0], ["<s>", 0.0], ["</s>", 0.0], ["▁hi", -1.5]],
        },
        "added_tokens": [],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_edge_abi_export_mmap_parity_c99_header_and_cli(tmp_path: Path) -> None:
    """Verify .sched.bin, .weights.bin, setun_abi.h, CLI export-edge, and C99 struct parity."""
    # 1. Untied M1 model + BPE tokenizer + --include-ddr-bin via CLI
    ttape_untied = _build_test_m1_ttape(tmp_path / "untied", tie_embeddings=False)
    model_u = load_m1_model(ttape_untied)
    tok_bpe = _make_utf8_test_tokenizer(tmp_path / "tok_bpe.json", model_u.config.vocab_size)

    out_cli = tmp_path / "edge_cli"
    stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = cli_main(
            [
                "export-edge",
                str(ttape_untied),
                "--out-dir",
                str(out_cli),
                "--tokenizer",
                str(tok_bpe),
                "--hw-max-rows",
                "32",
                "--include-ddr-bin",
            ]
        )
    assert rc == 0
    assert "[setun export-edge]" in stderr_buf.getvalue()

    sched_bin = out_cli / f"{ttape_untied.stem}.sched.bin"
    wt_bin = out_cli / f"{ttape_untied.stem}.weights.bin"
    abi_h = out_cli / "setun_abi.h"
    ddr_json = out_cli / f"{ttape_untied.stem}.ddr.json"
    assert sched_bin.exists() and wt_bin.exists() and abi_h.exists() and ddr_json.exists()

    view, tensors, vocab = verify_and_inspect_edge_bundle(sched_bin, wt_bin)
    assert view.n_layers == model_u.config.n_layers
    assert view.d_model == model_u.config.d_model
    assert view.hw_max_rows == 32
    assert view.tie_word_embeddings is False
    assert len(view.projections) == model_u.config.n_layers * 7
    assert len(view.tiles) > len(view.projections)
    assert len(vocab) >= model_u.config.vocab_size

    np.testing.assert_array_equal(tensors["tok_embeddings"], model_u.tok_embeddings)
    np.testing.assert_array_equal(tensors["final_norm"], model_u.final_norm)
    assert "lm_head" in tensors
    np.testing.assert_array_equal(tensors["lm_head"], model_u.lm_head)
    np.testing.assert_array_equal(tensors["rope_cos"], model_u.rope_cos)
    np.testing.assert_array_equal(tensors["rope_sin"], model_u.rope_sin)
    np.testing.assert_array_equal(tensors["layers.0.attn_norm"], model_u.layers[0].attn_norm)

    # 2. Re-export against pre-existing --ddr-manifest and Unigram tokenizer + tied embeddings
    ttape_tied = _build_test_m1_ttape(tmp_path / "tied", tie_embeddings=True)
    tok_uni = _make_unigram_tokenizer(tmp_path / "tok_uni.json")
    rep_direct = export_m1_edge_bundle(
        ttape_tied,
        tmp_path / "edge_direct",
        tokenizer_path=tok_uni,
    )
    v_tied, t_tied, voc_tied = verify_and_inspect_edge_bundle(
        rep_direct.sched_bin_path, rep_direct.weights_bin_path
    )
    assert v_tied.tie_word_embeddings is True
    assert "lm_head" not in t_tied
    assert "▁hi" in voc_tied

    rep_from_manifest = export_m1_edge_bundle(
        ttape_untied,
        tmp_path / "edge_from_man",
        ddr_manifest=ddr_json,
    )
    assert rep_from_manifest.arena_fnv1a_64 == view.arena_fnv1a_64

    # 3. Compile setun_abi.h under strict C99 compiler if available on PATH
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is not None:
        probe_c = tmp_path / "probe_abi.c"
        probe_bin = tmp_path / "probe_abi"
        probe_c.write_text(
            '#include "setun_abi.h"\n'
            "int main(void) {\n"
            f"  if (sizeof(setun_sched_header_t) != {SCHED_HEADER_STRUCT.size}) return 1;\n"
            f"  if (sizeof(setun_weights_header_t) != {WEIGHTS_HEADER_STRUCT.size}) return 2;\n"
            f"  if (sizeof(setun_tensor_entry_t) != {TENSOR_ENTRY_STRUCT.size}) return 3;\n"
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                cc,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pedantic",
                f"-I{out_cli}",
                str(probe_c),
                "-o",
                str(probe_bin),
            ],
            check=True,
        )
        subprocess.run([str(probe_bin)], check=True)


def test_edge_abi_tamper_and_validation_guards(tmp_path: Path) -> None:
    """Verify fail-closed rejection on M0 tapes, bad magic, truncation, and FNV-1a-64 flips."""
    with pytest.raises(ValueError, match="not an M1 TTAPE-extended"):
        export_m1_edge_bundle(Path("models/m0_toy.ttape"), tmp_path / "bad_m0")

    with pytest.raises(ValueError, match="exceeds"):
        _pack_fixed_ascii("x" * 64, 16, "model_type")

    ttape = _build_test_m1_ttape(tmp_path / "base", tie_embeddings=True)
    model = load_m1_model(ttape)
    bad_cfg = dataclasses.replace(model.config, hidden_act="gelu_unknown")
    bad_model = dataclasses.replace(model, config=bad_cfg)
    from setun.runtime.edge_abi import _pack_sched_bin
    from setun.runtime.schedule import compile_m1_schedule
    from setun.runtime.weight_loader import (
        build_m0_ddr_arena,
        export_ttape_sd_image,
        report_from_ddr_manifest,
    )

    sd = export_ttape_sd_image(ttape, tmp_path / "sd_chk")
    wl_rep, _ = report_from_ddr_manifest(model, sd.manifest_path)
    sched = compile_m1_schedule(model, wl_rep)
    with pytest.raises(ValueError, match="Unsupported hidden_act"):
        _pack_sched_bin(bad_model, sched)
    assert build_m0_ddr_arena(model).arena_fnv1a_64 == wl_rep.arena_fnv1a_64

    rep = export_m1_edge_bundle(ttape, tmp_path / "ok")
    s_raw = bytearray(rep.sched_bin_path.read_bytes())
    w_raw = bytearray(rep.weights_bin_path.read_bytes())

    # Truncated headers
    trunc_s = tmp_path / "trunc.sched.bin"
    trunc_s.write_bytes(b"short")
    with pytest.raises(ValueError, match="truncated"):
        verify_and_inspect_edge_bundle(trunc_s, rep.weights_bin_path)

    trunc_w = tmp_path / "trunc.weights.bin"
    trunc_w.write_bytes(b"short")
    with pytest.raises(ValueError, match="truncated"):
        verify_and_inspect_edge_bundle(rep.sched_bin_path, trunc_w)

    # Bad magics
    bad_sm = tmp_path / "badm.sched.bin"
    bad_sm.write_bytes(b"XXXX" + s_raw[4:])
    with pytest.raises(ValueError, match="Invalid .sched.bin magic"):
        verify_and_inspect_edge_bundle(bad_sm, rep.weights_bin_path)

    bad_wm = tmp_path / "badm.weights.bin"
    bad_wm.write_bytes(b"XXXX" + w_raw[4:])
    with pytest.raises(ValueError, match="Invalid .weights.bin magic"):
        verify_and_inspect_edge_bundle(rep.sched_bin_path, bad_wm)

    # Truncated .sched.bin payload
    short_sp = tmp_path / "shortp.sched.bin"
    short_sp.write_bytes(bytes(s_raw[:-4]))
    with pytest.raises(ValueError, match="payload size mismatch"):
        verify_and_inspect_edge_bundle(short_sp, rep.weights_bin_path)

    # Bit-flipped .sched.bin payload -> FNV-1a-64 mismatch
    flip_s = bytearray(s_raw)
    flip_s[-1] ^= 0xFF
    flip_sp = tmp_path / "flips.sched.bin"
    flip_sp.write_bytes(bytes(flip_s))
    with pytest.raises(ValueError, match=".sched.bin FNV-1a-64 mismatch"):
        verify_and_inspect_edge_bundle(flip_sp, rep.weights_bin_path)

    # Arena FNV-1a-64 mismatch between .sched.bin and .weights.bin
    other_ttape = _build_test_m1_ttape(tmp_path / "other_m1", tie_embeddings=False)
    rep_other = export_m1_edge_bundle(other_ttape, tmp_path / "other_out")
    with pytest.raises(ValueError, match="Arena FNV-1a-64 mismatch"):
        verify_and_inspect_edge_bundle(rep.sched_bin_path, rep_other.weights_bin_path)

    # Bit-flipped .weights.bin payload -> FNV-1a-64 mismatch
    flip_w = bytearray(w_raw)
    flip_w[-1] ^= 0xFF
    flip_wp = tmp_path / "flipw.weights.bin"
    flip_wp.write_bytes(bytes(flip_w))
    with pytest.raises(ValueError, match=".weights.bin FNV-1a-64 mismatch"):
        verify_and_inspect_edge_bundle(rep.sched_bin_path, flip_wp)

    # Corrupted tensor FNV-1a-64 inside .weights.bin (recompute outer payload_fnv1a_64)
    from setun.ref.format import _fnv1a_64

    tampered_t = bytearray(w_raw)
    b_off0 = TENSOR_ENTRY_STRUCT.unpack_from(w_raw, 64)[7]
    tampered_t[b_off0] ^= 0x01
    new_pay_crc = _fnv1a_64(bytes(tampered_t[WEIGHTS_HEADER_STRUCT.size :]))
    tampered_t[56:64] = new_pay_crc.to_bytes(8, "little")
    t_bad_p = tmp_path / "tbad.weights.bin"
    t_bad_p.write_bytes(bytes(tampered_t))
    with pytest.raises(ValueError, match="Tensor FNV-1a-64 mismatch"):
        verify_and_inspect_edge_bundle(rep.sched_bin_path, t_bad_p)

    # Misaligned tensor byte_offset inside first tensor entry (offset 64 + 72 = 136)
    unaligned_w = bytearray(w_raw)
    unaligned_w[64 + 72] = 4
    new_pay_crc2 = _fnv1a_64(bytes(unaligned_w[WEIGHTS_HEADER_STRUCT.size :]))
    unaligned_w[56:64] = new_pay_crc2.to_bytes(8, "little")
    unaligned_p = tmp_path / "unaligned.weights.bin"
    unaligned_p.write_bytes(bytes(unaligned_w))
    with pytest.raises(ValueError, match="not 64B-aligned"):
        verify_and_inspect_edge_bundle(rep.sched_bin_path, unaligned_p)
