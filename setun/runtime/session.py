"""Stateful multi-turn M1 runtime sessions with KV continuation & streaming (Task 8.1a)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from setun.ref.m1 import M1KVCache, M1Model, TraceHook, load_m1_model
from setun.runtime.m0_runner import HybridDecodeSummary
from setun.runtime.m1_runner import HybridM1Runner, open_m1_backend, slice_m1_model
from setun.runtime.schedule import M1LaunchSchedule
from setun.runtime.tokenizer import HFTokenizerLite
from setun.runtime.weight_loader import report_from_ddr_manifest


def argmax_sample(logits: np.ndarray) -> int:
    """Deterministic greedy argmax sampler with lowest-index tie-breaking."""
    arr = np.asarray(logits)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"[setun.runtime.session:argmax_sample] expected non-empty 1D logits, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("[setun.runtime.session:argmax_sample] logits contain NaN or Inf.")
    return int(np.argmax(arr))


@dataclass(frozen=True)
class SessionTurnResult:
    """Telemetry and token record for a single multi-turn session step."""

    turn_index: int
    input_tokens: tuple[int, ...]
    generated_tokens: tuple[int, ...]
    prefill_steps: int
    decode_steps: int
    forward_steps: int
    gemv_calls: int
    cycles: int
    bus_beats: int
    bytes_moved: int
    logits: np.ndarray


class M1Session:
    """Stateful KV-cached multi-turn decoder session backed by a staged HybridM1Runner."""

    def __init__(self, runner: HybridM1Runner, prefill_batch_size: int = 1) -> None:
        self.runner = runner
        self.model = runner.model
        self.kv_cache = M1KVCache.empty(self.model.config)
        self._history: list[int] = []
        self._kv_len: int = 0
        self._last_logits: np.ndarray | None = None
        self._last_turn: SessionTurnResult | None = None
        self.prefill_batch_size: int = max(1, int(prefill_batch_size))
        self.turn_count: int = 0

    @property
    def token_history(self) -> tuple[int, ...]:
        return tuple(self._history)

    @property
    def kv_length(self) -> int:
        return self._kv_len

    @property
    def max_seq_len(self) -> int:
        return self.model.config.max_seq_len

    @property
    def last_turn(self) -> SessionTurnResult | None:
        return self._last_turn

    def reset(self, *, keep_prefix: int = 0) -> None:
        """Reset KV cache and token history, optionally retaining `keep_prefix` cached tokens."""
        if keep_prefix < 0 or keep_prefix > self._kv_len:
            raise ValueError(
                f"[setun.runtime.session] keep_prefix={keep_prefix} outside committed KV range "
                f"[0, {self._kv_len}]."
            )
        self.kv_cache.k_cache[:, keep_prefix:, :, :] = 0.0
        self.kv_cache.v_cache[:, keep_prefix:, :, :] = 0.0
        self._history = self._history[:keep_prefix]
        self._kv_len = keep_prefix
        self._last_logits = None
        self._last_turn = None
        if keep_prefix == 0:
            self.turn_count = 0

    def stream_tokens(
        self,
        prompt_tokens: Sequence[int] = (),
        *,
        max_new_tokens: int = 16,
        stop_on_eos: bool = False,
        eos_token_id: int | None = None,
        trace_hook: TraceHook | None = None,
    ) -> Iterator[int]:
        """Advance KV cache by `prompt_tokens` and stream up to `max_new_tokens` greedy IDs."""
        if max_new_tokens < 0:
            raise ValueError(
                f"[setun.runtime.session] max_new_tokens must be >= 0, got {max_new_tokens}."
            )
        in_toks = [int(t) for t in prompt_tokens]
        new_base_len = len(self._history) + len(in_toks)
        if new_base_len == 0:
            raise ValueError("[setun.runtime.session] Initial turn requires non-empty prompt.")
        kv_needed = new_base_len + max(0, max_new_tokens - 1)
        if kv_needed > self.max_seq_len:
            raise ValueError(
                f"[setun.runtime.session] Turn requires {kv_needed} KV positions, exceeding "
                f"max_seq_len={self.max_seq_len}."
            )

        gemv0 = self.runner.gemv_calls
        cyc0 = self.runner.total_cycles
        beat0 = self.runner.total_bus_beats
        bytes0 = self.runner.total_bytes_moved

        self._history.extend(in_toks)
        if self._kv_len == len(self._history) and self._last_logits is None:
            self._kv_len -= 1

        rem_pf = len(self._history) - self._kv_len
        if rem_pf > 1 and self.prefill_batch_size > 1 and trace_hook is None:
            self._last_logits, _ = self.runner.prefill_tokens(
                self._history[self._kv_len :],
                start_pos=self._kv_len,
                kv_cache=self.kv_cache,
                batch_size=self.prefill_batch_size,
            )
            self._kv_len = len(self._history)
            prefill_steps = rem_pf
        else:
            prefill_steps = 0
            while self._kv_len < len(self._history):
                tok = self._history[self._kv_len]
                self._last_logits, _ = self.runner.forward_token(
                    tok, pos=self._kv_len, kv_cache=self.kv_cache, trace_hook=trace_hook
                )
                self._kv_len += 1
                prefill_steps += 1

        assert self._last_logits is not None
        generated: list[int] = []
        decode_steps = 0
        for step in range(max_new_tokens):
            nxt = argmax_sample(self._last_logits)
            self._history.append(nxt)
            generated.append(nxt)
            yield nxt
            if stop_on_eos and eos_token_id is not None and nxt == eos_token_id:
                break
            if step + 1 < max_new_tokens:
                self._last_logits, _ = self.runner.forward_token(
                    nxt, pos=self._kv_len, kv_cache=self.kv_cache, trace_hook=trace_hook
                )
                self._kv_len += 1
                decode_steps += 1

        t_idx = self.turn_count
        self.turn_count += 1
        self._last_turn = SessionTurnResult(
            turn_index=t_idx,
            input_tokens=tuple(in_toks),
            generated_tokens=tuple(generated),
            prefill_steps=prefill_steps,
            decode_steps=decode_steps,
            forward_steps=prefill_steps + decode_steps,
            gemv_calls=self.runner.gemv_calls - gemv0,
            cycles=self.runner.total_cycles - cyc0,
            bus_beats=self.runner.total_bus_beats - beat0,
            bytes_moved=self.runner.total_bytes_moved - bytes0,
            logits=self._last_logits.copy(),
        )

    def continue_turn(
        self,
        prompt_tokens: Sequence[int] = (),
        *,
        max_new_tokens: int = 16,
        stop_on_eos: bool = False,
        eos_token_id: int | None = None,
        on_token: Callable[[int], None] | None = None,
        trace_hook: TraceHook | None = None,
    ) -> SessionTurnResult:
        """Execute one turn synchronously and return its `SessionTurnResult`."""
        for tok in self.stream_tokens(
            prompt_tokens,
            max_new_tokens=max_new_tokens,
            stop_on_eos=stop_on_eos,
            eos_token_id=eos_token_id,
            trace_hook=trace_hook,
        ):
            if on_token is not None:
                on_token(tok)
        assert self._last_turn is not None
        return self._last_turn

    def stream_text(
        self,
        prompt: str | Sequence[int] = (),
        *,
        tokenizer: HFTokenizerLite,
        max_new_tokens: int = 16,
        add_bos_if_empty: bool = True,
        stop_on_eos: bool = False,
        trace_hook: TraceHook | None = None,
    ) -> Iterator[str]:
        """Encode `prompt` (if str) and yield UTF-8 text chunks without mojibake."""
        if isinstance(prompt, str):
            in_toks = tokenizer.encode(
                prompt, add_bos=(add_bos_if_empty and len(self._history) == 0)
            )
        else:
            in_toks = [int(t) for t in prompt]

        emitted: list[int] = []
        prev_text = ""
        for tok_id in self.stream_tokens(
            in_toks,
            max_new_tokens=max_new_tokens,
            stop_on_eos=stop_on_eos,
            eos_token_id=tokenizer.eos_id if stop_on_eos else None,
            trace_hook=trace_hook,
        ):
            emitted.append(tok_id)
            cur_text = tokenizer.decode(emitted)
            safe_text = cur_text.rstrip("\ufffd")
            if len(safe_text) > len(prev_text):
                yield safe_text[len(prev_text) :]
                prev_text = safe_text

        if emitted:
            final_text = tokenizer.decode(emitted)
            if len(final_text) > len(prev_text):
                yield final_text[len(prev_text) :]

    def summary(self) -> HybridDecodeSummary:
        """Return cumulative hardware execution telemetry across all turns in this session."""
        first_in = self._last_turn.input_tokens if self._last_turn is not None else ()
        last_gen = self._last_turn.generated_tokens if self._last_turn is not None else ()
        return self.runner.summary(first_in, last_gen)


@contextmanager
def open_m1_session(
    model_or_path: M1Model | Path | str,
    *,
    backend: str = "ref",
    max_layers: int | None = None,
    hw_max_rows: int | None = None,
    clk_freq_hz: float | None = None,
    rand_reset_seed: int | None = None,
    ram_wait_jitter_seed: int = 0,
    board_uri: str | None = None,
    csr_json: Path | None = None,
    verify_weights: bool | None = None,
    ddr_manifest: Path | None = None,
    schedule: M1LaunchSchedule | Path | str | None = None,
) -> Iterator[M1Session]:
    """Open `backend`, stage `.ttape` weights once in DDR, and yield a stateful `M1Session`."""
    raw_model = (
        model_or_path if isinstance(model_or_path, M1Model) else load_m1_model(model_or_path)
    )
    eff = slice_m1_model(raw_model, max_layers=max_layers)
    do_verify = (backend == "board") if verify_weights is None else bool(verify_weights)
    preload_bin: Path | None = None
    preload_foot = 0
    if ddr_manifest is not None:
        rep_pre, preload_bin = report_from_ddr_manifest(eff, ddr_manifest)
        preload_foot = rep_pre.total_footprint_bytes

    with open_m1_backend(
        eff,
        backend,
        ram_init=preload_bin if backend in ("ref", "sim") else None,
        extra_footprint_bytes=preload_foot,
        rand_reset_seed=rand_reset_seed,
        ram_wait_jitter_seed=ram_wait_jitter_seed,
        board_uri=board_uri,
        csr_json=csr_json,
    ) as drv:
        runner = HybridM1Runner(
            eff,
            drv,
            hw_max_rows=hw_max_rows,
            clk_freq_hz=clk_freq_hz,
            verify_weights=do_verify,
            ddr_manifest=ddr_manifest,
            schedule=schedule,
        )
        yield M1Session(runner)
