"""Task 7.2: Hybrid M1 decode engine (GEMV on TernaryAccel, non-linear ops on host)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from setun.ref.format import PackedTernaryTensor
from setun.ref.m1 import (
    M1KVCache,
    M1Model,
    TraceHook,
    forward_m1_prefill,
    forward_m1_token,
)
from setun.ref.ops import greedy_argmax
from setun.runtime.driver import AccelDriver, open_backend
from setun.runtime.m0_runner import PROJ_NAMES, HybridDecodeSummary
from setun.runtime.schedule import (
    M1LaunchSchedule,
    compile_m1_schedule,
    load_m1_schedule,
    validate_schedule_against_report,
)
from setun.runtime.weight_loader import (
    StagedProjection,
    TTapeChecksumSummary,
    build_m0_ddr_arena,
    report_from_ddr_manifest,
    stage_m0_model_to_ddr,
)


def slice_m1_model(model: M1Model, max_layers: int | None = None) -> M1Model:
    """Return a shallow M1Model view truncated to `max_layers` (`1..n_layers`)."""
    if max_layers is None:
        return model
    total_l = len(model.layers)
    if not (1 <= max_layers <= total_l):
        raise ValueError(
            f"[setun.runtime.m1_runner] max_layers={max_layers} out of range [1, {total_l}]."
        )
    if max_layers == total_l:
        return model
    return replace(
        model,
        config=replace(model.config, n_layers=max_layers),
        layers=model.layers[:max_layers],
        unpacked_cache={},
    )


@contextmanager
def open_m1_backend(
    model: M1Model,
    backend: str,
    *,
    rows: int = 4,
    max_layers: int | None = None,
    ram_init: Path | str | None = None,
    extra_footprint_bytes: int = 0,
    rand_reset_seed: int | None = None,
    ram_wait_jitter_seed: int = 0,
    board_uri: str | None = None,
    csr_json: Path | str | None = None,
) -> Iterator[AccelDriver]:
    """Open an AccelDriver sized to `model` geometry and DDR arena footprint."""
    eff = slice_m1_model(model, max_layers=max_layers)
    cfg = eff.config
    projs = [getattr(ly, p) for ly in eff.layers for p in PROJ_NAMES]
    max_k_raw = max(p.n_cols for p in projs)
    max_k_pad = ((max_k_raw + cfg.group_size - 1) // cfg.group_size) * cfg.group_size
    max_k = max(256, max_k_pad)
    max_rows = max(256, max(p.n_rows for p in projs))
    beat_bits = max(64, 2 * cfg.lanes)

    base_foot = (
        extra_footprint_bytes
        if (backend == "board" and extra_footprint_bytes > 0)
        else build_m0_ddr_arena(eff).total_footprint_bytes
    )
    batch_scratch = 16 * max_k + 16 * max_rows * 4 + 4096
    need_b = max(base_foot, extra_footprint_bytes) + batch_scratch
    ram_needed = ((need_b + 0x10_0000 - 1) // 0x10_0000) * 0x10_0000
    main_ram_size = max(0x40_0000, ram_needed)

    with open_backend(
        backend,
        rows=rows,
        lanes=cfg.lanes,
        group_size=cfg.group_size,
        beat_bits=beat_bits,
        max_k=max_k,
        max_rows=max_rows,
        main_ram_size=main_ram_size,
        ram_init=ram_init,
        rand_reset_seed=rand_reset_seed,
        ram_wait_jitter_seed=ram_wait_jitter_seed,
        board_uri=board_uri,
        csr_json=csr_json,
    ) as drv:
        yield drv


class HybridM1Runner:
    """Stages M1 ternary weights in DDR once and executes hybrid decoding via AccelDriver."""

    def __init__(
        self,
        model: M1Model,
        driver: AccelDriver,
        *,
        max_layers: int | None = None,
        hw_max_rows: int | None = None,
        clk_freq_hz: float | None = None,
        verify_weights: bool = False,
        ddr_manifest: Path | str | None = None,
        container_crc: TTapeChecksumSummary | None = None,
        schedule: M1LaunchSchedule | Path | str | None = None,
    ) -> None:
        self.model = slice_m1_model(model, max_layers=max_layers)
        self.driver = driver
        self.hw_max_rows = hw_max_rows
        self.clk_freq_hz = (
            float(clk_freq_hz)
            if clk_freq_hz is not None
            else driver.async_driver.layout.clk_freq_hz
        )
        self.forward_steps: int = 0
        self.gemv_calls: int = 0
        self._last_act_bytes: bytes | None = None
        self._cur_act_bank: int = 0
        self.total_cycles: int = 0
        self.total_bus_beats: int = 0
        self.total_bytes_moved: int = 0

        if ddr_manifest is not None:
            self.weight_load_report, _ = report_from_ddr_manifest(self.model, ddr_manifest)
        else:
            self.weight_load_report = stage_m0_model_to_ddr(
                self.model,
                driver,
                verify=verify_weights,
                container_crc=container_crc,
            )
        self._staged: dict[str, StagedProjection] = self.weight_load_report.projections
        self.act_addr: int = self.weight_load_report.act_addr
        self.out_addr: int = self.weight_load_report.out_addr

        t_info = self.driver.read_csr("tile_info")
        b_caps = self.driver.read_csr("buf_caps")
        self._hw_rows: int = max(1, t_info & 0xFF)
        self._hw_lanes: int = max(1, (t_info >> 8) & 0xFF)
        hw_max_k = max(self._hw_lanes, b_caps & 0xFFFF)
        hw_cap_rows = (b_caps >> 16) & 0xFFFF
        if hw_cap_rows > 0:
            self.hw_max_rows = (
                hw_cap_rows if self.hw_max_rows is None else min(self.hw_max_rows, hw_cap_rows)
            )
        self._tile_act_slices: int = max(8 * (hw_max_k // self._hw_lanes), 128)

        projs_all = [getattr(ly, p) for ly in self.model.layers for p in PROJ_NAMES]
        max_n_rows = max(p.n_rows for p in projs_all)
        max_k_pad = max(
            ((p.n_cols + p.group_size - 1) // p.group_size) * p.group_size for p in projs_all
        )
        self.batch_act_addr: int = (self.out_addr + max_n_rows * 4 + 63) & ~63
        self.batch_out_addr: int = (self.batch_act_addr + 16 * max_k_pad + 63) & ~63
        self._last_batch_act_key: tuple[int, bytes] | None = None
        if schedule is not None:
            sched_obj = (
                schedule if isinstance(schedule, M1LaunchSchedule) else load_m1_schedule(schedule)
            )
            validate_schedule_against_report(sched_obj, self.model, self.weight_load_report)
            self.schedule: M1LaunchSchedule | None = sched_obj
        else:
            self.schedule = None

    def compile_schedule(self) -> M1LaunchSchedule:
        """Compile a static `M1LaunchSchedule` matching this runner's staged DDR arena."""
        return compile_m1_schedule(
            self.model, self.weight_load_report, hw_max_rows=self.hw_max_rows
        )

    def _gemv_hw_scheduled(
        self,
        layer_idx: int,
        proj_name: str,
        x_q: np.ndarray,
    ) -> np.ndarray:
        assert self.schedule is not None
        psched = self.schedule.projections[(layer_idx, proj_name)]
        x_pad = (
            x_q if psched.k_pad == psched.k_cols else np.pad(x_q, (0, psched.k_pad - psched.k_cols))
        )
        if self._last_batch_act_key is not None:
            self._last_act_bytes = None
            self._last_batch_act_key = None
        act_bytes = x_pad.tobytes()
        can_reuse = self._last_act_bytes == act_bytes
        if not can_reuse:
            self._cur_act_bank ^= 1
            self.driver.dma_write(self.schedule.act_addr, act_bytes)
            self._last_act_bytes = act_bytes

        for idx, tile in enumerate(psched.tiles):
            reuse = can_reuse or idx > 0
            self.driver.launch(
                num_rows=tile.num_rows,
                k_cols=tile.k_cols,
                group_size=tile.group_size,
                shift=tile.shift,
                weight_addr=tile.weight_addr,
                scale_addr=tile.scale_addr,
                act_addr=0 if reuse else self.schedule.act_addr,
                out_addr=tile.out_addr,
                act_bank=self._cur_act_bank,
                reuse_acts=reuse,
                act_scale=1.0,
                req_enable=False,
            )
            self.driver.wait()
            pm = self.driver.perf(clk_freq_hz=self.clk_freq_hz)
            self.gemv_calls += 1
            self.total_cycles += pm.cycles
            self.total_bus_beats += pm.bus_beats
            self.total_bytes_moved += pm.bytes_moved

        raw_out = self.driver.dma_read(psched.out_addr, psched.out_bytes)
        return np.frombuffer(raw_out, dtype="<i4").astype(np.int64)

    def _gemv_hw(
        self,
        layer_idx: int,
        proj_name: str,
        packed: PackedTernaryTensor,
        x_q: np.ndarray,
    ) -> np.ndarray:
        if self.schedule is not None:
            return self._gemv_hw_scheduled(layer_idx, proj_name, x_q)
        key = f"layers.{layer_idx}.{proj_name}"
        slot = self._staged[key]

        n_groups = (packed.n_cols + packed.group_size - 1) // packed.group_size
        k_pad = n_groups * packed.group_size
        x_pad = np.pad(x_q, (0, k_pad - packed.n_cols))
        if self._last_batch_act_key is not None:
            self._last_act_bytes = None
            self._last_batch_act_key = None
        act_bytes = x_pad.tobytes()
        can_reuse = self._last_act_bytes == act_bytes
        if not can_reuse:
            self._cur_act_bank ^= 1
            self.driver.dma_write(self.act_addr, act_bytes)
            self._last_act_bytes = act_bytes

        row_limit = packed.n_rows if self.hw_max_rows is None else self.hw_max_rows
        chunk_rows = max(16, (row_limit // 16) * 16) if row_limit >= 16 else max(1, row_limit)
        row_w_bytes = slot.w_bytes // packed.n_rows
        row_s_bytes = slot.s_bytes // packed.n_rows

        for r0 in range(0, packed.n_rows, chunk_rows):
            r_cnt = min(chunk_rows, packed.n_rows - r0)
            self.driver.launch(
                num_rows=r_cnt,
                k_cols=packed.n_cols,
                group_size=packed.group_size,
                shift=packed.shift,
                weight_addr=slot.w_addr + r0 * row_w_bytes,
                scale_addr=slot.s_addr + r0 * row_s_bytes,
                act_addr=0 if (can_reuse or r0 > 0) else self.act_addr,
                out_addr=self.out_addr + r0 * 4,
                act_bank=self._cur_act_bank,
                reuse_acts=(can_reuse or r0 > 0),
                act_scale=1.0,
                req_enable=False,
            )
            self.driver.wait()
            pm = self.driver.perf(clk_freq_hz=self.clk_freq_hz)
            self.gemv_calls += 1
            self.total_cycles += pm.cycles
            self.total_bus_beats += pm.bus_beats
            self.total_bytes_moved += pm.bytes_moved

        raw_out = self.driver.dma_read(self.out_addr, packed.n_rows * 4)
        return np.frombuffer(raw_out, dtype="<i4").astype(np.int64)

    def _gemm_hw(
        self,
        layer_idx: int,
        proj_name: str,
        packed: PackedTernaryTensor,
        x_q_2d: np.ndarray,
    ) -> np.ndarray:
        total_b = int(x_q_2d.shape[0])
        n_groups = (packed.n_cols + packed.group_size - 1) // packed.group_size
        k_pad = n_groups * packed.group_size
        slices_per_tok = max(1, k_pad // self._hw_lanes)
        hw_b_cap = (
            1 if self._hw_rows <= 1 else max(1, min(16, self._tile_act_slices // slices_per_tok))
        )

        x_pad_2d = (
            np.ascontiguousarray(x_q_2d, dtype=np.int8)
            if k_pad == packed.n_cols
            else np.pad(x_q_2d, ((0, 0), (0, k_pad - packed.n_cols)))
        )

        if self.schedule is not None:
            psched = self.schedule.projections[(layer_idx, proj_name)]
            tile_specs = [
                (t.num_rows, t.weight_addr, t.scale_addr, t.group_size, t.shift)
                for t in psched.tiles
            ]
        else:
            slot = self._staged[f"layers.{layer_idx}.{proj_name}"]
            row_limit = packed.n_rows if self.hw_max_rows is None else self.hw_max_rows
            chunk_rows = max(16, (row_limit // 16) * 16) if row_limit >= 16 else max(1, row_limit)
            row_w_bytes = slot.w_bytes // packed.n_rows
            row_s_bytes = slot.s_bytes // packed.n_rows
            tile_specs = [
                (
                    min(chunk_rows, packed.n_rows - r0),
                    slot.w_addr + r0 * row_w_bytes,
                    slot.s_addr + r0 * row_s_bytes,
                    packed.group_size,
                    packed.shift,
                )
                for r0 in range(0, packed.n_rows, chunk_rows)
            ]

        sub_outs: list[np.ndarray] = []
        for b0 in range(0, total_b, hw_b_cap):
            sub_b = min(hw_b_cap, total_b - b0)
            if sub_b == 1:
                sub_outs.append(self._gemv_hw(layer_idx, proj_name, packed, x_q_2d[b0])[None, :])
                continue

            self._last_act_bytes = None
            act_bytes = x_pad_2d[b0 : b0 + sub_b].tobytes()
            b_key = (sub_b, act_bytes)
            can_reuse = self._last_batch_act_key == b_key
            if not can_reuse:
                self.driver.dma_write(self.batch_act_addr, act_bytes)
                self._last_batch_act_key = b_key

            tile_parts: list[np.ndarray] = []
            col_off = 0
            for t_idx, (r_cnt, w_addr, s_addr, g_sz, sh) in enumerate(tile_specs):
                reuse = can_reuse or (t_idx > 0)
                t_out_addr = self.batch_out_addr + col_off * sub_b * 4
                self.driver.launch(
                    num_rows=r_cnt,
                    k_cols=packed.n_cols,
                    group_size=g_sz,
                    shift=sh,
                    weight_addr=w_addr,
                    scale_addr=s_addr,
                    act_addr=0 if reuse else self.batch_act_addr,
                    out_addr=t_out_addr,
                    act_bank=self._cur_act_bank,
                    reuse_acts=reuse,
                    act_scale=1.0,
                    req_enable=False,
                    batch_size=sub_b,
                )
                self.driver.wait()
                pm = self.driver.perf(clk_freq_hz=self.clk_freq_hz)
                self.gemv_calls += 1
                self.total_cycles += pm.cycles
                self.total_bus_beats += pm.bus_beats
                self.total_bytes_moved += pm.bytes_moved

                raw_t = self.driver.dma_read(t_out_addr, sub_b * r_cnt * 4)
                tile_parts.append(
                    np.frombuffer(raw_t, dtype="<i4").reshape(sub_b, r_cnt).astype(np.int64)
                )
                col_off += r_cnt

            sub_outs.append(
                tile_parts[0] if len(tile_parts) == 1 else np.concatenate(tile_parts, axis=1)
            )

        return sub_outs[0] if len(sub_outs) == 1 else np.concatenate(sub_outs, axis=0)

    def prefill_tokens(
        self,
        token_ids: Sequence[int],
        start_pos: int,
        kv_cache: M1KVCache,
        *,
        batch_size: int = 16,
        return_all_logits: bool = False,
        trace_hook: TraceHook | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched M1 prompt prefill on `TernaryAccel` (Track E `4.9` & `8.4`)."""
        toks = [int(t) for t in token_ids]
        if not toks:
            raise ValueError("[setun.runtime.m1_runner] token_ids must be non-empty.")
        if batch_size <= 1 or len(toks) == 1 or trace_hook is not None:
            all_lg: list[np.ndarray] = []
            logits = np.empty(0, dtype=np.float32)
            hidden = np.empty(0, dtype=np.float32)
            for idx, tid in enumerate(toks):
                logits, hidden = self.forward_token(
                    tid, pos=start_pos + idx, kv_cache=kv_cache, trace_hook=trace_hook
                )
                if return_all_logits:
                    all_lg.append(logits)
            return (np.stack(all_lg, axis=0) if return_all_logits else logits), hidden

        logits_out, hidden_out = forward_m1_prefill(
            self.model,
            toks,
            start_pos,
            kv_cache,
            mode="integer",
            batch_size=batch_size,
            return_all_logits=return_all_logits,
            gemm_fn=self._gemm_hw,
        )
        self.forward_steps += len(toks)
        return logits_out, hidden_out

    def forward_token(
        self,
        token_id: int,
        pos: int,
        kv_cache: M1KVCache,
        trace_hook: TraceHook | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run one hybrid M1 decode step (`TernaryAccel` GEMVs + host norms/RoPE/GQA/SubLN)."""
        logits, final_hidden = forward_m1_token(
            self.model,
            token_id,
            pos,
            kv_cache,
            mode="integer",
            gemv_fn=self._gemv_hw,
            trace_hook=trace_hook,
        )
        self.forward_steps += 1
        return logits, final_hidden

    def summary(
        self,
        prompt_tokens: Sequence[int],
        generated_tokens: Sequence[int],
    ) -> HybridDecodeSummary:
        cpt = (
            float(self.total_cycles) / float(self.forward_steps) if self.forward_steps > 0 else 0.0
        )
        util = (
            float(self.total_bus_beats) / float(self.total_cycles) if self.total_cycles > 0 else 0.0
        )
        mb_s = (
            (float(self.total_bytes_moved) * self.clk_freq_hz) / (float(self.total_cycles) * 1e6)
            if self.total_cycles > 0
            else 0.0
        )
        return HybridDecodeSummary(
            backend_clk_hz=self.clk_freq_hz,
            prompt_tokens=tuple(int(t) for t in prompt_tokens),
            generated_tokens=tuple(int(t) for t in generated_tokens),
            forward_steps=self.forward_steps,
            gemv_calls=self.gemv_calls,
            total_cycles=self.total_cycles,
            cycles_per_token=round(cpt, 2),
            total_bus_beats=self.total_bus_beats,
            bus_utilization=round(util, 6),
            total_bytes_moved=self.total_bytes_moved,
            mb_per_sec=round(mb_s, 4),
        )

    def generate_greedy(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int,
        *,
        on_token: Callable[[int], None] | None = None,
        trace_hook: TraceHook | None = None,
    ) -> tuple[list[int], np.ndarray, np.ndarray, HybridDecodeSummary]:
        if not prompt_tokens:
            raise ValueError("[setun.runtime.m1_runner] prompt_tokens must be non-empty.")
        if max_new_tokens < 0:
            raise ValueError(
                f"[setun.runtime.m1_runner] max_new_tokens must be >= 0, got {max_new_tokens}."
            )

        kv_cache = M1KVCache.empty(self.model.config)
        pos = 0
        logits = np.zeros(self.model.config.vocab_size, dtype=np.float32)
        hidden = np.zeros(self.model.config.d_model, dtype=np.float32)

        for tok in prompt_tokens:
            logits, hidden = self.forward_token(
                int(tok), pos=pos, kv_cache=kv_cache, trace_hook=trace_hook
            )
            pos += 1

        generated: list[int] = []
        for _ in range(max_new_tokens):
            next_tok = greedy_argmax(logits)
            generated.append(next_tok)
            if on_token is not None:
                on_token(next_tok)
            if pos < self.model.config.max_seq_len and len(generated) < max_new_tokens:
                logits, hidden = self.forward_token(
                    next_tok, pos=pos, kv_cache=kv_cache, trace_hook=trace_hook
                )
                pos += 1

        return generated, logits, hidden, self.summary(prompt_tokens, generated)


def run_m1_greedy(
    model: M1Model,
    *,
    backend: str = "ref",
    prompt_tokens: Sequence[int] = (1,),
    max_new_tokens: int = 16,
    max_layers: int | None = None,
    hw_max_rows: int | None = None,
    clk_freq_hz: float | None = None,
    rand_reset_seed: int | None = None,
    ram_wait_jitter_seed: int = 0,
    board_uri: str | None = None,
    csr_json: Path | str | None = None,
    verify_weights: bool | None = None,
    ddr_manifest: Path | str | None = None,
    schedule: M1LaunchSchedule | Path | str | None = None,
    on_token: Callable[[int], None] | None = None,
    trace_hook: TraceHook | None = None,
) -> tuple[list[int], np.ndarray, np.ndarray, HybridDecodeSummary]:
    """Open `backend`, stage M1 weights once, and run greedy hybrid token generation."""
    eff = slice_m1_model(model, max_layers=max_layers)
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
        return runner.generate_greedy(
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            on_token=on_token,
            trace_hook=trace_hook,
        )
