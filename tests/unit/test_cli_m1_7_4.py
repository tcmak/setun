"""Task 7.4 unit tests: M1 CLI text streaming, UTF-8 byte fallback, and fast FNV-1a parity."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from setun.cli import main as cli_main
from setun.ref.format import _fnv1a_32, _fnv1a_32_py, _fnv1a_64, _fnv1a_64_py
from setun.ref.m1 import load_m1_model
from setun.runtime.m1_runner import run_m1_greedy
from setun.runtime.tokenizer import HFTokenizerLite
from tests.unit.test_m1_runner import _build_test_m1_ttape


def _make_utf8_test_tokenizer(tok_path: Path, vocab_size: int) -> Path:
    vocab: dict[str, int] = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "\u2581Setun": 3,
        "\u2581is": 4,
        "\u2581fast": 5,
        "<0xE2>": 6,
        "<0x80>": 7,
        "<0x94>": 8,
        "<0x0A>": 9,
    }
    for idx in range(10, max(vocab_size, 16)):
        vocab[f"\u2581tok{idx}"] = idx
    tok_json = {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": [{"content": "<s>", "id": 1}, {"content": "</s>", "id": 2}],
    }
    tok_path.write_text(json.dumps(tok_json), encoding="utf-8")
    return tok_path


def test_fnv1a_c_and_python_parity_including_strided_views() -> None:
    assert _fnv1a_32(b"") == 0x811C9DC5
    assert _fnv1a_64(b"") == 0xCBF29CE484222325

    buf = bytearray(bytes(range(256)) * 37 + b"setun-1958")
    assert _fnv1a_32(buf) == _fnv1a_32_py(buf)
    assert _fnv1a_64(buf) == _fnv1a_64_py(buf)

    strided = memoryview(buf)[::3]
    assert _fnv1a_32(strided) == _fnv1a_32_py(strided)
    assert _fnv1a_64(strided) == _fnv1a_64_py(strided)


def test_utf8_multibyte_byte_fallback_and_cli_m1_streaming(tmp_path: Path) -> None:
    ttape_path = _build_test_m1_ttape(tmp_path)
    model = load_m1_model(ttape_path)
    tok_path = _make_utf8_test_tokenizer(tmp_path / "tokenizer.json", model.config.vocab_size)
    tok = HFTokenizerLite.from_file(tok_path)

    # Multi-byte UTF-8 em-dash (<0xE2><0x80><0x94>) + newline (<0x0A>) reassembly
    assert tok.decode([1, 3, 6, 7, 8, 4, 9, 5, 2]) == "Setun\u2014 is\n fast"

    # End-to-end M1 CLI run without --trace
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli_main(
            [
                "run",
                str(ttape_path),
                "--backend",
                "ref",
                "--prompt",
                "Setun",
                "--tokenizer",
                str(tok_path),
                "--tokens",
                "4",
            ]
        )
    assert rc == 0
    assert "[setun run]" not in out_buf.getvalue()
    assert "[setun run] backend=ref" in err_buf.getvalue()
    assert "[setun perf] total_cycles=" in err_buf.getvalue()

    # Verify streaming holdback on multi-byte UTF-8 lead bytes + EOF flush
    _, _, _, real_summ = run_m1_greedy(model, backend="ref", prompt_tokens=[1], max_new_tokens=1)

    def _fake_run_m1(*_a, on_token=None, **_kw):
        seq = [3, 6, 7, 8, 6]
        for t in seq:
            if on_token is not None:
                on_token(t)
        return seq, np.zeros(16, dtype=np.float32), np.zeros(16, dtype=np.float32), real_summ

    out_utf8 = io.StringIO()
    err_utf8 = io.StringIO()
    with (
        patch("setun.cli.run_m1_greedy", side_effect=_fake_run_m1),
        contextlib.redirect_stdout(out_utf8),
        contextlib.redirect_stderr(err_utf8),
    ):
        assert (
            cli_main(
                [
                    "run",
                    str(ttape_path),
                    "--prompt",
                    "Setun",
                    "--tokenizer",
                    str(tok_path),
                    "--tokens",
                    "5",
                ]
            )
            == 0
        )
    assert out_utf8.getvalue().rstrip("\n") == "Setun\u2014\ufffd"

    # Verify ref_tokens.json 5x64 canonical golden vector structure
    ref = json.loads(Path("tests/vectors/ref_tokens.json").read_text("utf-8"))
    assert ref["num_prompts"] == 5 and ref["max_new_tokens"] == 64
    assert sum(len(p["integer_new_tokens"]) for p in ref["prompts"]) == 320
