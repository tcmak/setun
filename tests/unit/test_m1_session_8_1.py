"""Task 8.1a tests: multi-turn M1Session KV continuation, prefix reset, streaming & sim parity."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from setun.ref.m1 import generate_m1_greedy, load_m1_model
from setun.runtime import M1Session, argmax_sample, open_m1_session
from setun.runtime.m1_runner import slice_m1_model
from setun.runtime.tokenizer import HFTokenizerLite
from setun.runtime.weight_loader import export_ttape_sd_image
from tests.unit.test_m1_runner import _build_test_m1_ttape


def _make_session_tokenizer(tok_path: Path, vocab_size: int) -> HFTokenizerLite:
    vocab: dict[str, int] = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "\u2581Hello": 3,
        "\u2581world": 4,
        "<0xE2>": 5,
        "<0x80>": 6,
        "<0x94>": 7,
    }
    for idx in range(8, max(vocab_size, 16)):
        vocab[f"\u2581w{idx}"] = idx
    tok_path.write_text(
        json.dumps(
            {
                "model": {"type": "BPE", "vocab": vocab, "merges": []},
                "added_tokens": [{"content": "<s>", "id": 1}, {"content": "</s>", "id": 2}],
            }
        ),
        encoding="utf-8",
    )
    return HFTokenizerLite.from_file(tok_path)


def test_argmax_sample_deterministic_ties_and_guards() -> None:
    assert argmax_sample(np.array([-2.0, 4.5, 4.5, 1.0], dtype=np.float32)) == 1
    with pytest.raises(ValueError, match="non-empty 1D"):
        argmax_sample(np.array([], dtype=np.float32))
    with pytest.raises(ValueError, match="non-empty 1D"):
        argmax_sample(np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="NaN or Inf"):
        argmax_sample(np.array([0.0, np.nan, 1.0], dtype=np.float32))


def test_m1_session_multiturn_reset_and_streaming_ref(tmp_path: Path) -> None:
    ttape_path = _build_test_m1_ttape(tmp_path)
    model = load_m1_model(ttape_path)
    sd_rep = export_ttape_sd_image(ttape_path, tmp_path / "sd")

    with open_m1_session(ttape_path, backend="ref", ddr_manifest=sd_rep.manifest_path) as sess:
        assert isinstance(sess, M1Session)
        assert sess.last_turn is None
        assert sess.max_seq_len == model.config.max_seq_len

        # Validation guards before mutating session
        with pytest.raises(ValueError, match="non-empty prompt"):
            sess.continue_turn((), max_new_tokens=2)
        with pytest.raises(ValueError, match="max_new_tokens must be >= 0"):
            sess.continue_turn([1], max_new_tokens=-1)
        with pytest.raises(ValueError, match="exceeding max_seq_len"):
            sess.continue_turn([1] * (sess.max_seq_len + 1), max_new_tokens=1)

        # Turn 0: initial prompt [1, 3, 4] -> 3 greedy tokens
        seen_cb: list[int] = []
        t0 = sess.continue_turn([1, 3, 4], max_new_tokens=3, on_token=seen_cb.append)
        assert list(t0.generated_tokens) == seen_cb
        assert list(sess.token_history) == generate_m1_greedy(model, [1, 3, 4], max_new_tokens=3)
        assert sess.kv_length == len(sess.token_history) - 1

        # Turn 1: user appends [6, 7] -> 3 tokens, then Turn 2 continues () -> 2 more tokens
        prefix_after_user = [*sess.token_history, 6, 7]
        t1 = sess.continue_turn([6, 7], max_new_tokens=3)
        t2 = sess.continue_turn((), max_new_tokens=2)
        assert t1.turn_index == 1 and t2.turn_index == 2
        golden_multi = generate_m1_greedy(model, prefix_after_user, max_new_tokens=5)
        assert list(sess.token_history) == golden_multi

        # Prefix reset: retain [1, 3, 4] in KV cache without recomputing positions 0..2
        with pytest.raises(ValueError, match="outside committed KV range"):
            sess.reset(keep_prefix=sess.kv_length + 1)
        sess.reset(keep_prefix=3)
        assert sess.token_history == (1, 3, 4) and sess.kv_length == 3
        sess.continue_turn([5, 6], max_new_tokens=4)
        assert list(sess.token_history) == generate_m1_greedy(
            model, [1, 3, 4, 5, 6], max_new_tokens=4
        )

        # Zero-input continuation immediately after prefix reset
        sess.reset(keep_prefix=3)
        sess.continue_turn((), max_new_tokens=3)
        assert list(sess.token_history) == generate_m1_greedy(model, [1, 3, 4], max_new_tokens=3)

        # Full reset + prefill-only warmup (max_new_tokens=0) + continuation + stop_on_eos
        sess.reset()
        assert sess.turn_count == 0 and sess.kv_length == 0
        w = sess.continue_turn([1, 4], max_new_tokens=0)
        assert w.prefill_steps == 2 and w.decode_steps == 0 and w.generated_tokens == ()
        first_expected = generate_m1_greedy(model, [1, 4], max_new_tokens=3)[2]
        eos_res = sess.continue_turn(
            (), max_new_tokens=4, stop_on_eos=True, eos_token_id=first_expected
        )
        assert eos_res.generated_tokens == (first_expected,)
        assert sess.summary().forward_steps > 0

        # stream_text: str prompt + sequence prompt + partial UTF-8 byte holdback & EOF flush
        tok = _make_session_tokenizer(tmp_path / "tok.json", model.config.vocab_size)
        sess.reset()
        chunks_a = list(sess.stream_text("Hello", tokenizer=tok, max_new_tokens=2))
        chunks_b = list(sess.stream_text([4], tokenizer=tok, max_new_tokens=2))
        assert isinstance("".join(chunks_a + chunks_b), str)

        sess.reset()
        with patch("setun.runtime.session.argmax_sample", side_effect=[3, 5, 6, 7, 5]):
            utf8_chunks = list(
                sess.stream_text([1, 3], tokenizer=tok, max_new_tokens=5, stop_on_eos=True)
            )
        assert "".join(utf8_chunks) == "Hello\u2014\ufffd"


@pytest.mark.slow
def test_m1_session_multiturn_verilator_sim_parity(tmp_path: Path) -> None:
    ttape_path = _build_test_m1_ttape(tmp_path)
    full_model = load_m1_model(ttape_path)
    model_1l = slice_m1_model(full_model, max_layers=1)

    with open_m1_session(model_1l, backend="sim") as sess:
        sess.continue_turn([1, 3], max_new_tokens=2)
        assert list(sess.token_history) == generate_m1_greedy(model_1l, [1, 3], max_new_tokens=2)

        prefix2 = [*sess.token_history, 4]
        sess.continue_turn([4], max_new_tokens=2)
        assert list(sess.token_history) == generate_m1_greedy(model_1l, prefix2, max_new_tokens=2)
