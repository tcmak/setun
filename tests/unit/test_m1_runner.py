"""TDD tests for Track A Task 7.2: Hybrid M1 runner & layer-by-layer `setun diff` parity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.hf_bitnet_to_ttape import convert_hf_dir_to_ttape
from setun.cli import main as cli_main
from setun.ref.m1 import generate_m1_greedy, load_m1_model
from setun.runtime.trace import TraceRecorder, diff_traces
from setun.runtime.weight_loader import export_ttape_sd_image, load_ttape_to_ddr
from tests.unit.test_hf_bitnet_to_ttape import _make_synthetic_bitnet_dir


def _write_tiny_bpe_tokenizer(tok_path: Path) -> None:
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "▁": 3, "▁The": 4, "▁balanced": 5}
    for i in range(6, 64):
        vocab[f"tok{i}"] = i
    tok_path.write_text(
        json.dumps(
            {
                "added_tokens": [
                    {"id": 0, "content": "<unk>", "special": True},
                    {"id": 1, "content": "<s>", "special": True},
                    {"id": 2, "content": "</s>", "special": True},
                ],
                "model": {"type": "BPE", "vocab": vocab, "merges": [["▁", "T"]]},
            }
        ),
        encoding="utf-8",
    )


def _build_test_m1_ttape(tmp_path: Path, *, tie_embeddings: bool = True) -> Path:
    hf_dir = _make_synthetic_bitnet_dir(
        tmp_path / "hf_m1", vocab_size=64, tie_embeddings=tie_embeddings
    )
    ttape_path = tmp_path / "m1_test.ttape"
    convert_hf_dir_to_ttape(hf_dir, ttape_path, group_size=64, scale_mode="per_tensor")
    return ttape_path


def test_m1_runner_layer0_then_all_layers_bit_exact_and_row_tiling(tmp_path: Path) -> None:
    """Verify Layer-0-first & all-layer STRC parity + row-chunking when n_rows > max_rows."""
    from setun.runtime.m1_runner import open_m1_backend, run_m1_greedy, slice_m1_model

    ttape_path = _build_test_m1_ttape(tmp_path)
    full_model = load_m1_model(ttape_path)

    # 1. Layer 0 only (`max_layers=1`) golden vs AccelDriver('ref') trace diff
    m_l0 = slice_m1_model(full_model, max_layers=1)
    assert len(m_l0.layers) == 1
    rec_gold_l0 = TraceRecorder()
    seq_g0 = generate_m1_greedy(
        m_l0, [1, 7], max_new_tokens=3, mode="integer", trace_hook=rec_gold_l0
    )
    toks_g0 = seq_g0[2:]

    rec_drv_l0 = TraceRecorder()
    toks_d0, _, _, sum_l0 = run_m1_greedy(
        full_model,
        backend="ref",
        prompt_tokens=[1, 7],
        max_new_tokens=3,
        max_layers=1,
        verify_weights=True,
        trace_hook=rec_drv_l0,
    )
    assert toks_d0 == toks_g0
    assert diff_traces(rec_gold_l0.entries, rec_drv_l0.entries, atol=0.0, rtol=0.0).matched
    assert sum_l0.gemv_calls == sum_l0.forward_steps * 7

    # 2. All layers (`max_layers=None`) + forced row tiling (`hw_max_rows=64 < ffn=128`)
    rec_gold_all = TraceRecorder()
    seq_ga = generate_m1_greedy(
        full_model, [1, 7, 12], max_new_tokens=4, mode="integer", trace_hook=rec_gold_all
    )
    toks_ga = seq_ga[3:]
    rec_tiled = TraceRecorder()
    toks_ta, _, _, sum_tiled = run_m1_greedy(
        full_model,
        backend="ref",
        prompt_tokens=[1, 7, 12],
        max_new_tokens=4,
        hw_max_rows=64,
        trace_hook=rec_tiled,
    )
    assert toks_ta == toks_ga
    assert diff_traces(rec_gold_all.entries, rec_tiled.entries, atol=0.0, rtol=0.0).matched
    # ffn gate_proj & up_proj (128 rows) split into 2 row chunks each -> +2 launches/layer/step
    assert sum_tiled.gemv_calls > sum_tiled.forward_steps * 2 * 7

    # 3. weight_loader M1 support (load_ttape_to_ddr & export_ttape_sd_image)
    with open_m1_backend(full_model, "ref") as drv:
        wl_rep = load_ttape_to_ddr(ttape_path, drv, verify=True)
        assert wl_rep.verified is True
        assert len(wl_rep.projections) == 14
    sd_rep = export_ttape_sd_image(ttape_path, tmp_path / "sd_out")
    assert sd_rep.bin_path.exists() and sd_rep.manifest_path.exists()


def test_cli_m1_run_and_diff_with_tokenizer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `setun run` + `setun diff` CLI on M1 .ttape with --max-layers and --tokenizer."""
    ttape_path = _build_test_m1_ttape(tmp_path)
    tok_path = tmp_path / "tokenizer.json"
    _write_tiny_bpe_tokenizer(tok_path)

    tr_a = tmp_path / "ref_a.strc"
    tr_b = tmp_path / "ref_b.strc"
    rc1 = cli_main(
        [
            "run",
            str(ttape_path),
            "--backend",
            "ref",
            "--prompt",
            "The balanced",
            "--tokenizer",
            str(tok_path),
            "--tokens",
            "4",
            "--max-layers",
            "1",
            "--trace",
            str(tr_a),
        ]
    )
    assert rc1 == 0
    _ = capsys.readouterr()

    rc2 = cli_main(
        [
            "run",
            str(ttape_path),
            "--backend",
            "ref",
            "--prompt",
            "The balanced",
            "--tokenizer",
            str(tok_path),
            "--tokens",
            "4",
            "--max-layers",
            "1",
            "--trace",
            str(tr_b),
        ]
    )
    assert rc2 == 0
    _ = capsys.readouterr()
    assert cli_main(["diff", str(tr_a), str(tr_b)]) == 0


def test_m1_runner_guards(tmp_path: Path) -> None:
    """Verify fail-closed validation on invalid max_layers, token_id, and prompt_tokens."""
    from setun.ref.m1 import M1KVCache
    from setun.runtime.m1_runner import HybridM1Runner, open_m1_backend, slice_m1_model

    ttape_path = _build_test_m1_ttape(tmp_path)
    model = load_m1_model(ttape_path)

    with pytest.raises(ValueError, match="max_layers"):
        slice_m1_model(model, max_layers=0)
    with pytest.raises(ValueError, match="max_layers"):
        slice_m1_model(model, max_layers=99)

    with open_m1_backend(model, "ref") as drv:
        runner = HybridM1Runner(model, drv)
        with pytest.raises(ValueError, match="prompt_tokens"):
            runner.generate_greedy([], max_new_tokens=1)
        with pytest.raises(ValueError, match="max_new_tokens"):
            runner.generate_greedy([1], max_new_tokens=-1)
        with pytest.raises(ValueError, match="token_id"):
            runner.forward_token(999, 0, M1KVCache.empty(model.config))


@pytest.mark.slow
def test_m1_runner_verilator_sim_layer_by_layer_parity(tmp_path: Path) -> None:
    """Run M1 Layer 0 then all layers on real Verilator TernaryAccel DMA and `setun diff`."""
    ttape_path = _build_test_m1_ttape(tmp_path)
    tr_ref_l0 = tmp_path / "m1_l0_ref.strc"
    tr_sim_l0 = tmp_path / "m1_l0_sim.strc"

    assert (
        cli_main(
            [
                "run",
                str(ttape_path),
                "--backend",
                "ref",
                "--prompt",
                "1,5",
                "--tokens",
                "2",
                "--max-layers",
                "1",
                "--trace",
                str(tr_ref_l0),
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
                "sim",
                "--prompt",
                "1,5",
                "--tokens",
                "2",
                "--max-layers",
                "1",
                "--trace",
                str(tr_sim_l0),
            ]
        )
        == 0
    )
    assert cli_main(["diff", str(tr_ref_l0), str(tr_sim_l0)]) == 0

    tr_ref_all = tmp_path / "m1_all_ref.strc"
    tr_sim_all = tmp_path / "m1_all_sim.strc"
    assert (
        cli_main(
            [
                "run",
                str(ttape_path),
                "--backend",
                "ref",
                "--prompt",
                "1,5",
                "--tokens",
                "2",
                "--trace",
                str(tr_ref_all),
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
                "sim",
                "--prompt",
                "1,5",
                "--tokens",
                "2",
                "--trace",
                str(tr_sim_all),
            ]
        )
        == 0
    )
    assert cli_main(["diff", str(tr_ref_all), str(tr_sim_all)]) == 0


def test_hf_tokenizer_lite_unigram_and_byte_fallback(tmp_path: Path) -> None:
    """Cover Unigram Viterbi encoding, string merges, empty input, and <0xXX> byte fallback."""
    from setun.runtime.tokenizer import HFTokenizerLite

    uni_path = tmp_path / "uni_tok.json"
    uni_path.write_text(
        json.dumps(
            {
                "added_tokens": [{"id": 0, "content": "<unk>"}, {"id": 1, "content": "<s>"}],
                "model": {
                    "type": "Unigram",
                    "vocab": [
                        ["<unk>", 0.0],
                        ["<s>", 0.0],
                        ["</s>", 0.0],
                        ["▁", -1.0],
                        ["▁hi", -0.5],
                        ["<0x0A>", -2.0],
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    uni = HFTokenizerLite.from_file(uni_path)
    assert uni.encode("", add_bos=True) == [1]
    assert uni.encode("", add_bos=False) == []
    enc = uni.encode("hi\n?", add_bos=True)
    assert enc[0] == 1
    assert "hi\n" in uni.decode(enc)

    bpe_path = tmp_path / "bpe_str.json"
    bpe_path.write_text(
        json.dumps(
            {
                "model": {
                    "type": "BPE",
                    "vocab": {
                        "<unk>": 0,
                        "<s>": 1,
                        "</s>": 2,
                        "a": 3,
                        "b": 4,
                        "ab": 5,
                        "<0x0A>": 6,
                    },
                    "merges": ["a b"],
                }
            }
        ),
        encoding="utf-8",
    )
    bpe = HFTokenizerLite.from_file(bpe_path)
    ids = bpe.encode("ab\nz", add_bos=False)
    assert ids[:2] == [5, 6]
    assert bpe.decode([1, 5, 6, 2]) == "ab\n"


def test_ref_backend_large_main_ram_and_cached_fast_gemv() -> None:
    """Verify open_backend('ref', main_ram_size=...) & write-invalidated fast GEMV cache."""
    import numpy as np

    from setun.ref.format import PackedTernaryTensor
    from setun.ref.m0 import ternary_matvec_integer
    from setun.runtime.driver import open_backend

    rng = np.random.default_rng(72)
    n_rows, k_cols, group_size = 256, 256, 128
    n_groups = k_cols // group_size
    codes = rng.choice(np.array([0, 1, 2], dtype=np.uint8), size=(n_rows, k_cols))
    packed_bytes = (
        codes[:, 0::4] | (codes[:, 1::4] << 2) | (codes[:, 2::4] << 4) | (codes[:, 3::4] << 6)
    ).astype(np.uint8)
    scales = rng.integers(1, 500, size=(n_rows, n_groups), dtype=np.uint16)

    with open_backend(
        "ref", lanes=64, group_size=group_size, max_k=512, max_rows=512, main_ram_size=0x0100_0000
    ) as drv:
        assert drv.main_ram_size == 0x0100_0000
        w_addr = drv.main_ram_base + 0x0080_0000  # above 4 MiB boundary!
        s_addr = w_addr + 0x10_000
        a_addr = s_addr + 0x10_000
        o_addr = a_addr + 0x10_000
        drv.dma_write(w_addr, packed_bytes.tobytes())
        drv.dma_write(s_addr, scales.astype("<u2").tobytes())

        for seed_step in range(2):
            x_q = rng.integers(-127, 128, size=k_cols, dtype=np.int8)
            drv.dma_write(a_addr, x_q.tobytes())
            drv.launch(
                num_rows=n_rows,
                k_cols=k_cols,
                group_size=group_size,
                shift=3,
                weight_addr=w_addr,
                scale_addr=s_addr,
                act_addr=a_addr,
                out_addr=o_addr,
                act_scale=1.0,
                req_enable=False,
            )
            drv.wait()
            got = np.frombuffer(drv.dma_read(o_addr, n_rows * 4), dtype="<i4")
            ref = ternary_matvec_integer(
                PackedTernaryTensor(
                    packed_trits=packed_bytes.reshape(-1),
                    scales=scales,
                    n_rows=n_rows,
                    n_cols=k_cols,
                    group_size=group_size,
                    shift=3,
                ),
                x_q,
                lanes=64,
            ).astype("<i4")
            assert seed_step >= 0
            np.testing.assert_array_equal(got, ref)

        # Overwriting weights at w_addr must invalidate unpacked cache
        zero_packed = np.zeros_like(packed_bytes)
        drv.dma_write(w_addr, zero_packed.tobytes())
        drv.launch(
            num_rows=n_rows,
            k_cols=k_cols,
            group_size=group_size,
            shift=3,
            weight_addr=w_addr,
            scale_addr=s_addr,
            act_addr=a_addr,
            out_addr=o_addr,
            act_scale=1.0,
            req_enable=False,
        )
        drv.wait()
        got_zero = np.frombuffer(drv.dma_read(o_addr, n_rows * 4), dtype="<i4")
        np.testing.assert_array_equal(got_zero, np.zeros(n_rows, dtype="<i4"))
