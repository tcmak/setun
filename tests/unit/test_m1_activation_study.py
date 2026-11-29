"""TDD unit tests for Track A Task 1.8: M1 activation-precision study & ADR-002 table."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.hf_bitnet_to_ttape import convert_hf_dir_to_ttape
from setun.ref.m1 import load_m1_model
from tests.unit.test_hf_bitnet_to_ttape import _make_synthetic_bitnet_dir


def test_activation_precision_study_modes_and_markdown_table(tmp_path: Path) -> None:
    """Verify all 4 activation modes, hardware cost columns, & CLI output."""
    from scripts.m1_activation_study import (
        ACTIVATION_MODES,
        render_activation_study_markdown,
        run_activation_precision_study,
    )
    from scripts.m1_activation_study import (
        main as study_main,
    )

    assert set(ACTIVATION_MODES) == {
        "static_int8",
        "dynamic_per_token_int8",
        "dynamic_per_group_int8",
        "fp16_passthrough",
    }

    hf_dir = _make_synthetic_bitnet_dir(tmp_path / "hf_m1", vocab_size=64, tie_embeddings=True)
    ttape_path = tmp_path / "m1.ttape"
    convert_hf_dir_to_ttape(hf_dir, ttape_path, group_size=64, scale_mode="per_tensor")
    model = load_m1_model(ttape_path)

    seqs = [[1, 5, 9, 12, 3, 18, 22, 7], [1, 14, 2, 19, 31, 8, 4, 11]]
    report = run_activation_precision_study(model, seqs, calib_sequences=[seqs[0]])

    assert report["total_eval_tokens"] == 14
    assert float(report["ppl_fp32"]) > 1.0
    rows = report["results"]
    assert len(rows) == 4

    by_mode = {r["mode"]: r for r in rows}
    for m_name in ACTIVATION_MODES:
        r = by_mode[m_name]
        assert 0.0 <= float(r["top1_agreement"]) <= 1.0
        assert int(r["group_accum_bits"]) >= 16
        assert int(r["row_accum_bits"]) >= 32
        assert float(r["est_luts_per_mac"]) > 0.0

    # FP16 passthrough must cost substantially more LUTs/MAC than int8 per-token
    assert (
        by_mode["fp16_passthrough"]["est_luts_per_mac"]
        > 3.0 * by_mode["dynamic_per_token_int8"]["est_luts_per_mac"]
    )

    md = render_activation_study_markdown(report, model_label="synthetic/m1")
    assert "dynamic_per_token_int8" in md
    assert "fp16_passthrough" in md
    assert "LUTs / MAC" in md

    # CLI test using a saved sequences JSON file
    seq_json = tmp_path / "seqs.json"
    seq_json.write_text(json.dumps({"sequences": seqs}), encoding="utf-8")
    out_json = tmp_path / "study_out.json"
    out_md = tmp_path / "study_out.md"
    rc = study_main(
        [
            "--ttape",
            str(ttape_path),
            "--sequences-json",
            str(seq_json),
            "--json-out",
            str(out_json),
            "--md-out",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.exists() and out_md.exists()


def test_activation_precision_study_guards(tmp_path: Path) -> None:
    """Verify fail-closed validation on empty sequences or invalid activation mode."""
    from scripts.m1_activation_study import (
        forward_m1_token_act_mode,
        run_activation_precision_study,
    )
    from setun.ref.m1 import M1KVCache

    hf_dir = _make_synthetic_bitnet_dir(tmp_path / "hf_g", vocab_size=64, tie_embeddings=True)
    ttape_path = tmp_path / "g.ttape"
    convert_hf_dir_to_ttape(hf_dir, ttape_path, group_size=64, scale_mode="per_tensor")
    model = load_m1_model(ttape_path)

    with pytest.raises(ValueError, match="non-empty"):
        run_activation_precision_study(model, [])
    with pytest.raises(ValueError, match="at least 2 tokens"):
        run_activation_precision_study(model, [[1]])
    with pytest.raises(ValueError, match="act_mode"):
        forward_m1_token_act_mode(model, 1, 0, M1KVCache.empty(model.config), act_mode="bad_mode")


def test_gate1_numerics_and_adr002_recorded() -> None:
    """Verify Task 1.8 Gate 1 artifacts in docs/NUMERICS.md and docs/decisions.md."""
    num_md = Path("docs/NUMERICS.md").read_text(encoding="utf-8")
    assert "## 7. M1 Activation-Precision Study" in num_md
    assert "dynamic_per_token_int8" in num_md and "+1.16%" in num_md

    dec_md = Path("docs/decisions.md").read_text(encoding="utf-8")
    assert "ADR-002: Activation Precision and Granularity" in dec_md
    assert "Validated on M1 `1bitLLM/bitnet_b1_58-large` in Task 1.8" in dec_md
