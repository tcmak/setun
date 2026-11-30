"""TDD tests for Task 7.1 (M1 DDR memory budget) & preloaded DDR manifest fast path."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.hf_bitnet_to_ttape import convert_hf_dir_to_ttape
from setun.cli import main as cli_main
from setun.ref.m1 import M1Config, load_m1_model
from setun.runtime.weight_loader import export_ttape_sd_image
from tests.unit.test_hf_bitnet_to_ttape import _make_synthetic_bitnet_dir


def test_m1_memory_budget_700m_fits_ecpix5_and_de10nano() -> None:
    """Verify exact 700M M1 byte budget fits 512 MiB ECPIX-5 and 1024 MiB DE10-Nano."""
    from setun.runtime.memory_budget import (
        BOARD_RAM_BYTES,
        compute_m1_config_memory_budget,
        render_memory_budget_markdown,
    )

    cfg_700m = M1Config(
        model_type="llama",
        n_layers=24,
        d_model=1536,
        ffn_dim=4096,
        n_heads=16,
        n_kv_heads=16,
        head_dim=96,
        vocab_size=32002,
        max_seq_len=2048,
        rms_eps=1e-5,
        rope_theta=10000.0,
        hidden_act="silu",
        tie_word_embeddings=False,
        group_size=128,
        scale_mode="per_tensor",
    )

    assert BOARD_RAM_BYTES["ecpix5"] == 512 * 1024 * 1024
    assert BOARD_RAM_BYTES["de10nano"] == 1024 * 1024 * 1024

    b_2k_fp16 = compute_m1_config_memory_budget(cfg_700m, context_len=2048, kv_dtype="fp16")
    # 24 layers * (4*(1536*1536/4) + 3*(4096*1536/4)) = 169,869,312 B trits (162.00 MiB)
    assert b_2k_fp16.trit_bytes == 169_869_312
    # 24 * 2048 * 16 * 96 * 2 (K+V) * 2 B = 301,989,888 B (288.00 MiB)
    assert b_2k_fp16.kv_cache_bytes == 301_989_888
    assert b_2k_fp16.fits_hybrid_board["ecpix5"] is True
    assert b_2k_fp16.fits_hybrid_board["de10nano"] is True
    assert b_2k_fp16.fits_onboard_kv["ecpix5"] is True  # ~460.14 MiB <= 512 MiB!
    assert b_2k_fp16.fits_onboard_kv["de10nano"] is True

    b_2k_fp32 = compute_m1_config_memory_budget(cfg_700m, context_len=2048, kv_dtype="fp32")
    assert b_2k_fp32.kv_cache_bytes == 603_979_776  # 576.00 MiB
    assert b_2k_fp32.fits_hybrid_board["ecpix5"] is True  # Hybrid keeps KV on host!
    assert b_2k_fp32.fits_onboard_kv["ecpix5"] is False  # 172 + 576 = 748 MiB > 512 MiB
    assert b_2k_fp32.fits_onboard_kv["de10nano"] is True  # 748.14 MiB <= 1024 MiB!

    with pytest.raises(ValueError, match="kv_dtype"):
        compute_m1_config_memory_budget(cfg_700m, context_len=512, kv_dtype="int4")
    with pytest.raises(ValueError, match="context_len"):
        compute_m1_config_memory_budget(cfg_700m, context_len=0, kv_dtype="fp16")

    md = render_memory_budget_markdown([b_2k_fp16, b_2k_fp32], model_label="bitnet_b1_58-large")
    assert "512.00 MiB" in md and "1024.00 MiB" in md and "PASS" in md


def test_m1_runner_preloaded_ddr_manifest_skips_dma_upload(tmp_path: Path) -> None:
    """Verify `--ddr-manifest` preloads RAM without UART/DMA weight writes and matches ref."""
    hf_dir = _make_synthetic_bitnet_dir(tmp_path / "hf_m1", vocab_size=64, tie_embeddings=True)
    ttape_path = tmp_path / "m1_test.ttape"
    convert_hf_dir_to_ttape(hf_dir, ttape_path, group_size=64, scale_mode="per_tensor")

    sd_rep = export_ttape_sd_image(ttape_path, tmp_path / "sd")
    tr_staged = tmp_path / "staged.strc"
    tr_preload = tmp_path / "preload.strc"

    assert (
        cli_main(
            [
                "run",
                str(ttape_path),
                "--backend",
                "ref",
                "--prompt",
                "1,6",
                "--tokens",
                "3",
                "--trace",
                str(tr_staged),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "run",
                str(ttape_path),
                "--backend",
                "ref",
                "--ddr-manifest",
                str(sd_rep.manifest_path),
                "--prompt",
                "1,6",
                "--tokens",
                "3",
                "--trace",
                str(tr_preload),
            ]
        )
        == 0
    )
    assert cli_main(["diff", str(tr_staged), str(tr_preload)]) == 0
    from setun.runtime.memory_budget import compute_m1_model_memory_budget

    m1_loaded = load_m1_model(ttape_path)
    mb = compute_m1_model_memory_budget(m1_loaded, context_len=128, kv_dtype="fp16")
    import json

    assert mb.arena_bytes == sd_rep.arena_size_bytes
    manifest_obj = json.loads(sd_rep.manifest_path.read_text(encoding="utf-8"))
    assert mb.ddr_hybrid_total_bytes == manifest_obj["total_footprint_bytes"]
