"""AccelDriver Python hardware & simulation host abstraction (Task 3.3a).

Supports:
  - CocotbWishboneBackend (`cocotb`-direct master over SetunSimSoC.host_wb)
  - EtherboneBackend / LitexSimSession (`--backend sim` via litex_server + RemoteClient)
  - RefBusBackend (`--backend ref` golden behavioral bus backend for fast unit tests)
  - `--backend board` stdlib Etherbone (UDP/TCP) & UARTBone transport (Task 3.3b)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import parse_qs, urlparse

import numpy as np

from setun.ref.format import PackedTernaryTensor, unpack_ternary_tensor
from setun.ref.m0 import ternary_matvec_integer
from setun.ref.ops import requantize_int8, tile_gemm_fast, tile_gemv_fast

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CSR_JSON = REPO_ROOT / "reports" / "csr.json"
VALID_BACKENDS: tuple[str, ...] = ("ref", "sim", "board")
DEFAULT_BOARD_URI = "udp://192.168.1.50:1234"

ERR_FLAGS: tuple[tuple[int, str], ...] = (
    (0x1, "ERR_K_INVALID"),
    (0x2, "ERR_N_INVALID"),
    (0x4, "ERR_G_MISMATCH"),
    (0x8, "ERR_ADDR_ALIGN"),
)

_ETHERBONE_MAX_BURST_WORDS = 64  # <= 256 B per packet: fits serial2tcp databuf[2048] & UARTBone


class AccelHardwareError(RuntimeError):
    """Raised when TernaryAccel sets status.error == 1 on launch/wait."""


@dataclass(frozen=True)
class PerfMetrics:
    """Cycle-accurate CSR telemetry read after a TernaryAccel GEMV run."""

    cycles: int
    bus_beats: int
    sat_rows: int
    req_saturated: bool
    bytes_moved: int
    bus_utilization: float
    mb_per_sec: float


@dataclass(frozen=True)
class CSRRegSpec:
    name: str
    addr: int
    access: str  # "rw" or "ro"


class CSRLayout:
    """Register & memory map loaded from LiteX csr.json (`reports/csr.json`)."""

    def __init__(
        self,
        csr_json_path: Path = DEFAULT_CSR_JSON,
        *,
        main_ram_size_override: int | None = None,
    ) -> None:
        raw = json.loads(csr_json_path.read_text(encoding="utf-8"))
        self.registers: dict[str, CSRRegSpec] = {}
        self.short_aliases: dict[str, str] = {}
        for full_name, meta in raw["csr_registers"].items():
            spec = CSRRegSpec(
                name=full_name,
                addr=int(meta["addr"]),
                access=str(meta.get("type", "rw")),
            )
            self.registers[full_name] = spec
            if full_name.startswith("ternary_accel_"):
                short = full_name[len("ternary_accel_") :]
                self.short_aliases[short] = full_name

        mems = raw.get("memories", {})
        main_ram = mems.get("main_ram", {"base": 0x4000_0000, "size": 0x0040_0000})
        self.main_ram_base: int = int(main_ram["base"])
        self.main_ram_size: int = (
            int(main_ram_size_override)
            if main_ram_size_override is not None
            else int(main_ram["size"])
        )
        consts = raw.get("constants", {})
        self.clk_freq_hz: float = float(consts.get("config_clock_frequency") or 1_000_000)

    def resolve(self, name: str, caller: str) -> CSRRegSpec:
        canonical = self.short_aliases.get(name, name)
        spec = self.registers.get(canonical)
        if spec is None:
            raise KeyError(
                f"[setun.runtime.driver:{caller}] unknown CSR register {name!r} "
                f"(expected a register in csr.json such as 'ctrl', 'status', or 'ctrl_scratch')."
            )
        return spec


class AsyncBusBackend(Protocol):
    """Minimal 32-bit byte-addressed bus transport shared across cocotb, Etherbone, and ref."""

    async def read32(self, addr: int) -> int: ...

    async def write32(self, addr: int, value: int) -> None: ...

    async def read_words(self, addr: int, count: int) -> list[int]: ...

    async def write_words(self, addr: int, words: Sequence[int]) -> None: ...


class CocotbWishboneBackend:
    """Cocotb-direct 32-bit Wishbone master driving SetunSimSoC.host_wb."""

    def __init__(self, dut, clk_name: str = "sys_clk", prefix: str = "host_wb") -> None:
        self._dut = dut
        self._clk = getattr(dut, clk_name)
        self._adr = getattr(dut, f"{prefix}_adr")
        self._dat_w = getattr(dut, f"{prefix}_dat_w")
        self._dat_r = getattr(dut, f"{prefix}_dat_r")
        self._sel = getattr(dut, f"{prefix}_sel")
        self._cyc = getattr(dut, f"{prefix}_cyc")
        self._stb = getattr(dut, f"{prefix}_stb")
        self._we = getattr(dut, f"{prefix}_we")
        self._cti = getattr(dut, f"{prefix}_cti")
        self._bte = getattr(dut, f"{prefix}_bte")
        self._ack = getattr(dut, f"{prefix}_ack")

    async def read32(self, addr: int) -> int:
        from cocotb.triggers import ReadOnly, RisingEdge

        self._adr.value = (addr >> 2) & 0x3FFF_FFFF
        self._dat_w.value = 0
        self._sel.value = 0xF
        self._we.value = 0
        self._cti.value = 0
        self._bte.value = 0
        self._cyc.value = 1
        self._stb.value = 1
        while True:
            await ReadOnly()
            if int(self._ack.value) == 1:
                val = int(self._dat_r.value) & 0xFFFF_FFFF
                await RisingEdge(self._clk)
                break
            await RisingEdge(self._clk)
        self._cyc.value = 0
        self._stb.value = 0
        await RisingEdge(self._clk)
        return val

    async def write32(self, addr: int, value: int) -> None:
        from cocotb.triggers import ReadOnly, RisingEdge

        self._adr.value = (addr >> 2) & 0x3FFF_FFFF
        self._dat_w.value = int(value) & 0xFFFF_FFFF
        self._sel.value = 0xF
        self._we.value = 1
        self._cti.value = 0
        self._bte.value = 0
        self._cyc.value = 1
        self._stb.value = 1
        while True:
            await ReadOnly()
            if int(self._ack.value) == 1:
                await RisingEdge(self._clk)
                break
            await RisingEdge(self._clk)
        self._cyc.value = 0
        self._stb.value = 0
        self._we.value = 0
        await RisingEdge(self._clk)

    async def read_words(self, addr: int, count: int) -> list[int]:
        out: list[int] = []
        for idx in range(count):
            out.append(await self.read32(addr + 4 * idx))
        return out

    async def write_words(self, addr: int, words: Sequence[int]) -> None:
        for idx, word in enumerate(words):
            await self.write32(addr + 4 * idx, int(word))


class EtherboneBackend:
    """LiteX RemoteClient Etherbone backend (chunked & flow-controlled for serial2tcp safety)."""

    def __init__(self, client, poll_sleep_s: float = 0.0002) -> None:
        self._client = client
        self._poll_sleep_s = poll_sleep_s
        self._unacked_words = 0
        self._tcp_pipelined = bool(
            getattr(client, "tcp", False) and hasattr(client, "read_pipelined")
        )

    def _record_writes(self, n_words: int, fence_addr: int) -> None:
        if self._tcp_pipelined:
            return
        self._unacked_words += n_words
        if self._unacked_words >= _ETHERBONE_MAX_BURST_WORDS:
            self._client.read(fence_addr)
            self._unacked_words = 0

    async def read_addrs(self, addrs: Sequence[int]) -> list[int]:
        if self._tcp_pipelined:
            self._unacked_words = 0
            return [int(w) & 0xFFFF_FFFF for w in self._client.read_addrs(addrs)]
        return [await self.read32(a) for a in addrs]

    async def read32(self, addr: int) -> int:
        self._unacked_words = 0
        res = int(self._client.read(addr)) & 0xFFFF_FFFF
        if self._poll_sleep_s > 0.0:
            time.sleep(self._poll_sleep_s)
        return res

    async def write32(self, addr: int, value: int) -> None:
        self._client.write(addr, int(value) & 0xFFFF_FFFF)
        self._record_writes(1, addr)

    async def read_words(self, addr: int, count: int) -> list[int]:
        self._unacked_words = 0
        if self._tcp_pipelined:
            return [int(w) & 0xFFFF_FFFF for w in self._client.read_pipelined(addr, count)]
        words: list[int] = []
        offset = 0
        while offset < count:
            chunk = min(_ETHERBONE_MAX_BURST_WORDS, count - offset)
            res = self._client.read(addr + 4 * offset, length=chunk)
            if isinstance(res, int):
                words.append(res & 0xFFFF_FFFF)
            else:
                words.extend(int(w) & 0xFFFF_FFFF for w in res)
            offset += chunk
        return words

    async def write_words(self, addr: int, words: Sequence[int]) -> None:
        if self._tcp_pipelined:
            self._client.write_pipelined(addr, words)
            return
        total = len(words)
        offset = 0
        while offset < total:
            chunk = [
                int(w) & 0xFFFF_FFFF for w in words[offset : offset + _ETHERBONE_MAX_BURST_WORDS]
            ]
            chunk_addr = addr + 4 * offset
            self._client.write(chunk_addr, chunk)
            self._record_writes(len(chunk), chunk_addr)
            offset += len(chunk)


class RefBusBackend:
    """Bit-exact in-memory behavioral TernaryAccel + main_ram backend for fast unit tests."""

    def __init__(
        self,
        rows: int = 4,
        lanes: int = 64,
        group_size: int = 128,
        beat_bits: int = 256,
        max_k: int = 2048,
        max_rows: int = 2048,
        csr_layout: CSRLayout | None = None,
    ) -> None:
        self.layout = csr_layout or CSRLayout()
        self.rows = rows
        self.lanes = lanes
        self.group_size = group_size
        self.beat_bits = beat_bits
        self.max_k = max_k
        self.max_rows = max_rows
        self._ram = bytearray(self.layout.main_ram_size)
        self._csrs: dict[int, int] = {}
        self._unpack_cache: dict[
            tuple[int, int, int, int, int],
            tuple[np.ndarray, np.ndarray, int, int],
        ] = {}
        self._cache_max_end: int = 0
        act_cap = max(((max_k + group_size - 1) // group_size) * group_size, 4)
        self._act_banks: list[bytearray] = [bytearray(act_cap), bytearray(act_cap)]
        self._tile_acts: bytearray = bytearray(act_cap)
        self._init_csrs()

    def _reg_addr(self, name: str) -> int:
        return self.layout.resolve(name, "RefBusBackend").addr

    def _init_csrs(self) -> None:
        self._csrs[self._reg_addr("ctrl")] = 0x1
        self._csrs[self._reg_addr("cfg")] = (1 << 8) | 0
        self._csrs[self._reg_addr("info")] = (
            ((self.beat_bits & 0xFFF) << 20)
            | ((self.group_size & 0xFFF) << 8)
            | (self.lanes & 0xFF)
        )
        self._csrs[self._reg_addr("status")] = 0xC  # trit_ready | scale_ready
        self._csrs[self._reg_addr("tile_info")] = (
            ((self.group_size & 0xFFFF) << 16) | ((self.lanes & 0xFF) << 8) | (self.rows & 0xFF)
        )
        self._csrs[self._reg_addr("buf_caps")] = ((self.max_rows & 0xFFFF) << 16) | (
            self.max_k & 0xFFFF
        )
        self._csrs[self._reg_addr("dim_k")] = ((self.group_size & 0xFFFF) << 16) | (
            self.group_size & 0xFFFF
        )
        self._csrs[self._reg_addr("req_cfg")] = 1

    def _invalidate_ram_range(self, addr: int, n_bytes: int) -> None:
        if not self._unpack_cache or addr >= self._cache_max_end:
            return
        end = addr + n_bytes
        stale = [k for k, (_, _, lo, hi) in self._unpack_cache.items() if addr < hi and lo < end]
        for k in stale:
            del self._unpack_cache[k]
        self._cache_max_end = max((hi for _, _, _, hi in self._unpack_cache.values()), default=0)

    def _ram_slice(self, addr: int, n_bytes: int) -> slice:
        off = addr - self.layout.main_ram_base
        return slice(off, off + n_bytes)

    async def write_bytes(self, addr: int, data: bytes | bytearray | memoryview) -> None:
        mv = memoryview(data).cast("B")
        n = len(mv)
        self._invalidate_ram_range(addr, n)
        self._ram[self._ram_slice(addr, n)] = mv

    def _execute_launch(self, ctrl_val: int) -> None:
        cfg = self._csrs.get(self._reg_addr("cfg"), 0)
        shift = cfg & 0x3F
        num_rows = (cfg >> 8) & 0xFFFF
        batch_m1 = (cfg >> 24) & 0xFF
        batch_size = batch_m1 + 1
        req_enable = bool((ctrl_val >> 3) & 0x1)
        dim_k = self._csrs.get(self._reg_addr("dim_k"), 0)
        k_cols = dim_k & 0xFFFF
        g_cfg = (dim_k >> 16) & 0xFFFF

        w_addr = self._csrs.get(self._reg_addr("weight_addr"), 0)
        s_addr = self._csrs.get(self._reg_addr("scale_addr"), 0)
        a_addr = self._csrs.get(self._reg_addr("act_addr"), 0)
        o_addr = self._csrs.get(self._reg_addr("out_addr"), 0)

        max_tile_slices = max(8 * (self.max_k // self.lanes), 128)
        n_grp_chk = (max(k_cols, 1) + self.group_size - 1) // self.group_size
        slices_per_tok = (n_grp_chk * self.group_size) // self.lanes

        err = 0
        if (
            k_cols == 0
            or k_cols > self.max_k
            or batch_m1 > 15
            or (batch_size * slices_per_tok > max_tile_slices)
        ):
            err |= 0x1
        if num_rows == 0 or num_rows > self.max_rows or (self.rows == 1 and batch_m1 != 0):
            err |= 0x2
        if g_cfg != self.group_size:
            err |= 0x4
        if (
            (w_addr & 0x3)
            or (s_addr & 0x3)
            or (a_addr & 0x3)
            or (o_addr & 0x3)
            or ((w_addr == 0) != (s_addr == 0))
            or (req_enable and batch_m1 != 0)
        ):
            err |= 0x8

        if err != 0:
            self._csrs[self._reg_addr("status")] = (err << 8) | (1 << 4)
            self._csrs[self._reg_addr("perf_cycles")] = 0
            self._csrs[self._reg_addr("perf_bus_beats")] = 0
            self._csrs[self._reg_addr("perf_sat_rows")] = 0
            return

        n_groups = (k_cols + self.group_size - 1) // self.group_size
        k_pad = n_groups * self.group_size
        trit_bytes = num_rows * (k_pad // 4)
        scale_bytes = num_rows * n_groups * 2

        act_bank = (ctrl_val >> 5) & 0x1
        reuse_acts = bool((ctrl_val >> 6) & 0x1)

        if batch_size > 1:
            total_act_bytes = batch_size * k_pad
            if not reuse_acts and a_addr != 0:
                act_raw_b = bytes(memoryview(self._ram)[self._ram_slice(a_addr, total_act_bytes)])
                self._act_banks[act_bank][:k_pad] = act_raw_b[:k_pad]
                self._tile_acts[:total_act_bytes] = act_raw_b
            acts_2d = (
                np.frombuffer(self._tile_acts[:total_act_bytes], dtype=np.int8)
                .reshape(batch_size, k_pad)[:, :k_cols]
                .copy()
            )
            ck = (w_addr, s_addr, num_rows, k_cols, shift)
            cached = self._unpack_cache.get(ck)
            if cached is None:
                packed_trits = np.frombuffer(
                    memoryview(self._ram)[self._ram_slice(w_addr, trit_bytes)],
                    dtype=np.uint8,
                ).copy()
                scales_u16 = (
                    np.frombuffer(
                        memoryview(self._ram)[self._ram_slice(s_addr, scale_bytes)],
                        dtype="<u2",
                    )
                    .copy()
                    .reshape(num_rows, n_groups)
                )
                proj = PackedTernaryTensor(
                    packed_trits=packed_trits,
                    scales=scales_u16,
                    n_rows=num_rows,
                    n_cols=k_cols,
                    group_size=self.group_size,
                    shift=shift,
                )
                w_unp, s_unp, _ = unpack_ternary_tensor(proj)
                lo = min(w_addr, s_addr)
                hi = max(w_addr + trit_bytes, s_addr + scale_bytes)
                self._unpack_cache[ck] = (w_unp, s_unp, lo, hi)
                if hi > self._cache_max_end:
                    self._cache_max_end = hi
            else:
                w_unp, s_unp, _, _ = cached
            wide_2d = tile_gemm_fast(
                w_unp,
                acts_2d,
                s_unp,
                group_size=self.group_size,
                lanes=self.lanes,
                rows=self.rows,
                shift=shift,
            )
            out_i32_2d = wide_2d.astype("<i4")
            if o_addr != 0:
                self._ram[self._ram_slice(o_addr, batch_size * num_rows * 4)] = out_i32_2d.tobytes()
            out_beats = (batch_size * num_rows) if o_addr != 0 else 0
            act_beats = (total_act_bytes // 4) if (a_addr != 0 and not reuse_acts) else 0
            ws_beats = ((scale_bytes + 3) // 4) + (trit_bytes // 4)
            total_beats = act_beats + ws_beats + out_beats
            n_stripes = (num_rows + self.rows - 1) // self.rows
            comp_cycles = n_stripes * batch_size * slices_per_tok
            total_cycles = act_beats + max(ws_beats + out_beats, comp_cycles) + 16
            sat_count = 0
        else:
            if reuse_acts:
                acts_i8 = np.frombuffer(self._tile_acts[:k_cols], dtype=np.int8).copy()
            elif a_addr != 0:
                act_raw = bytes(memoryview(self._ram)[self._ram_slice(a_addr, k_pad)])
                self._act_banks[act_bank][:k_pad] = act_raw
                self._tile_acts[:k_pad] = act_raw
                acts_i8 = np.frombuffer(self._tile_acts[:k_cols], dtype=np.int8).copy()
            else:
                self._tile_acts[:k_pad] = self._act_banks[act_bank][:k_pad]
                acts_i8 = np.frombuffer(self._tile_acts[:k_cols], dtype=np.int8).copy()

            if num_rows * k_cols >= 16384 and k_cols % self.group_size == 0:
                ck = (w_addr, s_addr, num_rows, k_cols, shift)
                cached = self._unpack_cache.get(ck)
                if cached is None:
                    packed_trits = np.frombuffer(
                        memoryview(self._ram)[self._ram_slice(w_addr, trit_bytes)],
                        dtype=np.uint8,
                    ).copy()
                    scales_u16 = (
                        np.frombuffer(
                            memoryview(self._ram)[self._ram_slice(s_addr, scale_bytes)],
                            dtype="<u2",
                        )
                        .copy()
                        .reshape(num_rows, n_groups)
                    )
                    proj = PackedTernaryTensor(
                        packed_trits=packed_trits,
                        scales=scales_u16,
                        n_rows=num_rows,
                        n_cols=k_cols,
                        group_size=self.group_size,
                        shift=shift,
                    )
                    w_unp, s_unp, _ = unpack_ternary_tensor(proj)
                    lo = min(w_addr, s_addr)
                    hi = max(w_addr + trit_bytes, s_addr + scale_bytes)
                    self._unpack_cache[ck] = (w_unp, s_unp, lo, hi)
                    if hi > self._cache_max_end:
                        self._cache_max_end = hi
                else:
                    w_unp, s_unp, _, _ = cached
                wide = tile_gemv_fast(
                    w_unp,
                    acts_i8,
                    s_unp,
                    group_size=self.group_size,
                    lanes=self.lanes,
                    rows=self.rows,
                    shift=shift,
                )
            else:
                packed_trits = np.frombuffer(
                    bytes(self._ram[self._ram_slice(w_addr, trit_bytes)]), dtype=np.uint8
                ).copy()
                scales_u16 = (
                    np.frombuffer(
                        bytes(self._ram[self._ram_slice(s_addr, scale_bytes)]), dtype="<u2"
                    )
                    .copy()
                    .reshape(num_rows, n_groups)
                )
                proj = PackedTernaryTensor(
                    packed_trits=packed_trits,
                    scales=scales_u16,
                    n_rows=num_rows,
                    n_cols=k_cols,
                    group_size=self.group_size,
                    shift=shift,
                )
                wide = ternary_matvec_integer(proj, acts_i8, lanes=self.lanes)

            req_sym = bool((ctrl_val >> 4) & 0x1)
            sat_count = 0
            if req_enable:
                req_cfg = self._csrs.get(self._reg_addr("req_cfg"), 1)
                req_scale = req_cfg & 0xFFFF
                req_shift = (req_cfg >> 16) & 0x3F
                req_pairs = [
                    requantize_int8(int(v), scale_u16=req_scale, shift=req_shift, symmetric=req_sym)
                    for v in wide
                ]
                out_i8 = np.array([p[0] for p in req_pairs], dtype=np.int8)
                sat_count = sum(1 for p in req_pairs if p[1])
                if o_addr != 0:
                    self._ram[self._ram_slice(o_addr, num_rows)] = out_i8.tobytes()
                out_beats = (num_rows + 3) // 4 if o_addr != 0 else 0
            else:
                out_i32 = wide.astype("<i4")
                if o_addr != 0:
                    self._ram[self._ram_slice(o_addr, num_rows * 4)] = out_i32.tobytes()
                out_beats = num_rows if o_addr != 0 else 0

            act_beats = (k_pad // 4) if (a_addr != 0 and not reuse_acts) else 0
            read_beats = act_beats + ((scale_bytes + 3) // 4) + (trit_bytes // 4)
            total_beats = read_beats + out_beats
            total_cycles = total_beats + 16

        self._csrs[self._reg_addr("perf_cycles")] = total_cycles
        self._csrs[self._reg_addr("perf_bus_beats")] = total_beats
        self._csrs[self._reg_addr("perf_sat_rows")] = sat_count
        status = (num_rows << 16) | ((1 if sat_count > 0 else 0) << 5) | 0xC | 0x2
        self._csrs[self._reg_addr("status")] = status

    async def read32(self, addr: int) -> int:
        if (
            self.layout.main_ram_base
            <= addr
            < self.layout.main_ram_base + self.layout.main_ram_size
        ):
            raw = bytes(self._ram[self._ram_slice(addr, 4)])
            return int(struct.unpack("<I", raw)[0])
        return int(self._csrs.get(addr, 0)) & 0xFFFF_FFFF

    async def write32(self, addr: int, value: int) -> None:
        val = int(value) & 0xFFFF_FFFF
        if (
            self.layout.main_ram_base
            <= addr
            < self.layout.main_ram_base + self.layout.main_ram_size
        ):
            self._invalidate_ram_range(addr, 4)
            self._ram[self._ram_slice(addr, 4)] = struct.pack("<I", val)
            return
        self._csrs[addr] = val
        if addr == self._reg_addr("ctrl"):
            if (val >> 1) & 0x1:  # clear
                self._csrs[self._reg_addr("status")] = 0xC
                self._csrs[self._reg_addr("perf_cycles")] = 0
                self._csrs[self._reg_addr("perf_bus_beats")] = 0
                self._csrs[self._reg_addr("perf_sat_rows")] = 0
            if (val >> 2) & 0x1:  # start
                self._execute_launch(val)

    async def read_words(self, addr: int, count: int) -> list[int]:
        n_bytes = 4 * count
        ram_end = self.layout.main_ram_base + self.layout.main_ram_size
        if count > 0 and self.layout.main_ram_base <= addr and addr + n_bytes <= ram_end:
            mv = memoryview(self._ram)[self._ram_slice(addr, n_bytes)]
            return [int(x) for x in np.frombuffer(mv, dtype="<u4")]
        return [await self.read32(addr + 4 * i) for i in range(count)]

    async def write_words(self, addr: int, words: Sequence[int]) -> None:
        n_words = len(words)
        n_bytes = 4 * n_words
        ram_end = self.layout.main_ram_base + self.layout.main_ram_size
        if n_words > 0 and self.layout.main_ram_base <= addr and addr + n_bytes <= ram_end:
            self._invalidate_ram_range(addr, n_bytes)
            arr = np.asarray(words, dtype="<u4")
            self._ram[self._ram_slice(addr, n_bytes)] = arr.tobytes()
            return
        for i, w in enumerate(words):
            await self.write32(addr + 4 * i, int(w))


class AsyncAccelDriver:
    """Async host driver implementing write_csr, dma_write, dma_read, launch, wait, and perf."""

    def __init__(
        self,
        backend: AsyncBusBackend,
        csr_layout: CSRLayout | None = None,
    ) -> None:
        self.backend = backend
        self.layout = csr_layout or CSRLayout()
        self._last_launch_bytes: int = 0

    @property
    def main_ram_base(self) -> int:
        return self.layout.main_ram_base

    @property
    def main_ram_size(self) -> int:
        return self.layout.main_ram_size

    def _check_dma_bounds(self, addr: int, n_bytes: int, caller: str) -> None:
        if addr & 0x3:
            raise ValueError(
                f"[setun.runtime.driver:{caller}] DMA address must be 4-byte aligned "
                f"(expected addr[1:0] == 0, got 0x{addr:08x})."
            )
        if (
            n_bytes < 0
            or addr < self.main_ram_base
            or (addr + n_bytes) > (self.main_ram_base + self.main_ram_size)
        ):
            raise ValueError(
                f"[setun.runtime.driver:{caller}] range [0x{addr:08x}, 0x{addr + n_bytes:08x}) "
                f"is out of main_ram bounds [0x{self.main_ram_base:08x}, "
                f"0x{self.main_ram_base + self.main_ram_size:08x})."
            )

    async def read_csr(self, name: str) -> int:
        spec = self.layout.resolve(name, "read_csr")
        return await self.backend.read32(spec.addr)

    async def write_csr(self, name: str, value: int) -> None:
        spec = self.layout.resolve(name, "write_csr")
        if spec.access == "ro":
            raise PermissionError(
                f"[setun.runtime.driver:write_csr] CSR {spec.name!r} at 0x{spec.addr:08x} "
                f"is read-only (expected access='rw', got 'ro')."
            )
        if not (0 <= int(value) <= 0xFFFF_FFFF):
            raise ValueError(
                f"[setun.runtime.driver:write_csr] CSR {spec.name!r} requires a 32-bit unsigned "
                f"integer in [0, 0xffffffff], got {value}."
            )
        await self.backend.write32(spec.addr, int(value))

    async def dma_write(self, addr: int, data: bytes | bytearray | memoryview | np.ndarray) -> None:
        raw = data.tobytes() if isinstance(data, np.ndarray) else bytes(data)
        self._check_dma_bounds(addr, len(raw), "dma_write")
        if not raw:
            return
        rem = len(raw) % 4
        padded = raw if rem == 0 else raw + (b"\x00" * (4 - rem))
        write_bytes_fn = getattr(self.backend, "write_bytes", None)
        if write_bytes_fn is not None:
            await write_bytes_fn(addr, padded)
            return
        words = np.frombuffer(padded, dtype="<u4").tolist()
        await self.backend.write_words(addr, words)

    async def dma_read(self, addr: int, n_bytes: int) -> bytes:
        self._check_dma_bounds(addr, n_bytes, "dma_read")
        if n_bytes == 0:
            return b""
        n_words = (n_bytes + 3) // 4
        words = await self.backend.read_words(addr, n_words)
        raw = np.asarray(words, dtype="<u4").tobytes()
        return raw[:n_bytes]

    async def launch(
        self,
        *,
        num_rows: int,
        k_cols: int,
        group_size: int,
        shift: int,
        weight_addr: int = 0,
        scale_addr: int = 0,
        act_addr: int = 0,
        out_addr: int = 0,
        act_scale: float = 1.0,
        req_enable: bool = False,
        req_sym: bool = False,
        req_scale_u16: int = 1,
        req_shift: int = 0,
        act_bank: int = 0,
        reuse_acts: bool = False,
        batch_size: int = 1,
    ) -> None:
        if not (1 <= int(batch_size) <= 16):
            raise ValueError(
                f"[setun.runtime.driver:launch] batch_size must be in [1, 16], got {batch_size}."
            )
        if int(act_bank) not in (0, 1):
            raise ValueError(
                f"[setun.runtime.driver:launch] act_bank must be 0 or 1, got {act_bank}."
            )
        if not (0 <= int(shift) <= 30):
            raise ValueError(
                f"[setun.runtime.driver:launch] shift must be in [0, 30], got {shift}."
            )
        if req_enable:
            if not (0 <= int(req_shift) <= 62):
                raise ValueError(
                    f"[setun.runtime.driver:launch] req_shift must be in [0, 62], got {req_shift}."
                )
            if not (0 <= int(req_scale_u16) <= 0xFFFF):
                raise ValueError(
                    "[setun.runtime.driver:launch] req_scale_u16 must be in [0, 65535], "
                    f"got {req_scale_u16}."
                )
        cfg_word = (
            (((int(batch_size) - 1) & 0xFF) << 24) | ((int(num_rows) & 0xFFFF) << 8) | int(shift)
        )
        dim_word = ((int(group_size) & 0xFFFF) << 16) | (int(k_cols) & 0xFFFF)
        act_scale_bits = struct.unpack("<I", struct.pack("<f", float(act_scale)))[0]

        await self.write_csr("cfg", cfg_word)
        await self.write_csr("dim_k", dim_word)
        await self.write_csr("weight_addr", weight_addr)
        await self.write_csr("scale_addr", scale_addr)
        await self.write_csr("act_addr", act_addr)
        await self.write_csr("out_addr", out_addr)
        await self.write_csr("act_scale", act_scale_bits)
        if req_enable:
            req_word = ((int(req_shift) & 0x3F) << 16) | (int(req_scale_u16) & 0xFFFF)
            await self.write_csr("req_cfg", req_word)

        n_groups = (max(k_cols, 1) + max(group_size, 1) - 1) // max(group_size, 1)
        k_pad = n_groups * max(group_size, 1)
        w_bytes = (num_rows * (k_pad // 4)) if weight_addr != 0 else 0
        s_bytes = (num_rows * n_groups * 2) if scale_addr != 0 else 0
        bsz = int(batch_size)
        a_bytes = (bsz * k_pad) if (act_addr != 0 and not reuse_acts) else 0
        o_bytes = (num_rows if req_enable else bsz * num_rows * 4) if out_addr != 0 else 0
        self._last_launch_bytes = w_bytes + s_bytes + a_bytes + o_bytes

        ctrl_word = (
            0x1  # enable
            | (1 << 2)  # start
            | ((1 if req_enable else 0) << 3)
            | ((1 if req_sym else 0) << 4)
            | ((int(act_bank) & 0x1) << 5)
            | ((1 if reuse_acts else 0) << 6)
        )
        await self.write_csr("ctrl", ctrl_word)

    async def wait(self, max_polls: int = 100_000) -> int:
        last_status = 0
        for _ in range(max_polls):
            last_status = await self.read_csr("status")
            if (last_status >> 4) & 0x1:
                err_code = (last_status >> 8) & 0xF
                names = [label for bit, label in ERR_FLAGS if err_code & bit] or ["UNKNOWN_ERR"]
                raise AccelHardwareError(
                    f"[setun.runtime.driver:wait] TernaryAccel hardware legality error: "
                    f"status=0x{last_status:08x}, err_code=0x{err_code:x} ({'|'.join(names)})."
                )
            busy = last_status & 0x1
            done = (last_status >> 1) & 0x1
            if done == 1 and busy == 0:
                return (last_status >> 16) & 0xFFFF

        rows_so_far = (last_status >> 16) & 0xFFFF
        raise TimeoutError(
            f"[setun.runtime.driver:wait] timed out after {max_polls} status polls "
            f"(last status=0x{last_status:08x}, rows_completed={rows_so_far})."
        )

    async def perf(self, clk_freq_hz: float | None = None) -> PerfMetrics:
        read_addrs_fn = getattr(self.backend, "read_addrs", None)
        if read_addrs_fn is not None:
            addrs = [
                self.layout.resolve(n, "read_csr").addr
                for n in ("perf_cycles", "perf_bus_beats", "perf_sat_rows", "status")
            ]
            cycles, beats, sat_rows, status = await read_addrs_fn(addrs)
        else:
            cycles = await self.read_csr("perf_cycles")
            beats = await self.read_csr("perf_bus_beats")
            sat_rows = await self.read_csr("perf_sat_rows")
            status = await self.read_csr("status")
        req_sat = bool((status >> 5) & 0x1)

        freq = float(clk_freq_hz) if clk_freq_hz is not None else self.layout.clk_freq_hz
        util = (float(beats) / float(cycles)) if cycles > 0 else 0.0
        mb_s = (
            (float(self._last_launch_bytes) * freq) / (float(cycles) * 1e6) if cycles > 0 else 0.0
        )
        return PerfMetrics(
            cycles=cycles,
            bus_beats=beats,
            sat_rows=sat_rows,
            req_saturated=req_sat,
            bytes_moved=self._last_launch_bytes,
            bus_utilization=round(util, 6),
            mb_per_sec=round(mb_s, 4),
        )


def _run_immediate(coro):
    """Execute a non-yielding host coroutine synchronously without asyncio loop overhead."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise RuntimeError(
        "[setun.runtime.driver:_run_immediate] coroutine yielded unexpectedly on sync driver; "
        "use AsyncAccelDriver inside cocotb."
    )


class AccelDriver:
    """Synchronous host driver facade over AsyncAccelDriver for CLI & Etherbone/ref sessions."""

    def __init__(self, async_driver: AsyncAccelDriver) -> None:
        self.async_driver = async_driver

    @property
    def main_ram_base(self) -> int:
        return self.async_driver.main_ram_base

    @property
    def main_ram_size(self) -> int:
        return self.async_driver.main_ram_size

    def read_csr(self, name: str) -> int:
        return int(_run_immediate(self.async_driver.read_csr(name)))

    def write_csr(self, name: str, value: int) -> None:
        _run_immediate(self.async_driver.write_csr(name, value))

    def dma_write(self, addr: int, data: bytes | bytearray | memoryview | np.ndarray) -> None:
        _run_immediate(self.async_driver.dma_write(addr, data))

    def dma_read(self, addr: int, n_bytes: int) -> bytes:
        return bytes(_run_immediate(self.async_driver.dma_read(addr, n_bytes)))

    def launch(self, **kwargs) -> None:
        _run_immediate(self.async_driver.launch(**kwargs))

    def wait(self, max_polls: int = 100_000) -> int:
        return int(_run_immediate(self.async_driver.wait(max_polls=max_polls)))

    def perf(self, clk_freq_hz: float | None = None) -> PerfMetrics:
        return _run_immediate(self.async_driver.perf(clk_freq_hz=clk_freq_hz))


def _alloc_free_tcp_ports(count: int) -> list[int]:
    socks: list[socket.socket] = []
    ports: list[int] = []
    try:
        for _ in range(count):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            ports.append(int(s.getsockname()[1]))
            socks.append(s)
        return ports
    finally:
        for s in socks:
            s.close()


def _wait_tcp_listening(port: int, proc: subprocess.Popen, timeout_s: float = 15.0) -> None:
    """Wait until `port` enters TCP_LISTEN (0A) in /proc/net/tcp without connecting a client."""
    hex_port = f":{port:04X}"
    deadline = time.monotonic() + timeout_s
    proc_tcp = Path("/proc/net/tcp")
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(
                f"[setun.runtime.driver:_wait_tcp_listening] subprocess exited early "
                f"(rc={proc.returncode}) while waiting for TCP port {port}:\n{out}"
            )
        if proc_tcp.exists():
            for line in proc_tcp.read_text(encoding="utf-8").splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 4 and parts[1].endswith(hex_port) and parts[3] == "0A":
                    return
        time.sleep(0.02)
    raise TimeoutError(
        f"[setun.runtime.driver:_wait_tcp_listening] timed out after {timeout_s:.1f}s "
        f"waiting for port {port} to listen."
    )


def _terminate_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2.0)


_RAND_RESET_CPP = """#include "verilated.h"
#include <cstdlib>
namespace {
struct SetunRandResetInit {
  SetunRandResetInit() {
    Verilated::randReset(2);
    if (const char* s = std::getenv("SETUN_SIM_SEED")) Verilated::randSeed(std::atoi(s));
  }
} g_setun_rand_reset_init;
}
"""


@contextmanager
def _open_litex_sim_driver(
    *,
    rows: int = 4,
    lanes: int = 64,
    group_size: int = 128,
    beat_bits: int = 256,
    max_k: int = 2048,
    max_rows: int = 2048,
    main_ram_size: int = 0x400000,
    ram_init: Path | str | None = None,
    rand_reset_seed: int | None = None,
    ram_wait_jitter_seed: int = 0,
) -> Iterator[AccelDriver]:
    """Build/cache SetunSimSoC(with_uartbone=True) and attach litex_server + RemoteClient."""
    from litex.build.sim.config import SimConfig
    from litex.soc.integration.builder import Builder
    from litex.tools.litex_client import RemoteClient

    from targets.sim import SetunSimSoC

    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    h = hashlib.sha256()
    for src_rel in ("targets/sim.py", "setun/soc/ternary_accel.py"):
        h.update((REPO_ROOT / src_rel).read_bytes())
    for acc_py in sorted((REPO_ROOT / "setun/accelerators").glob("*.py")):
        h.update(acc_py.read_bytes())
    xtag = (
        f"_J{ram_wait_jitter_seed}_RR{int(rand_reset_seed is not None)}"
        if (ram_wait_jitter_seed != 0 or rand_reset_seed is not None)
        else ""
    )
    cfg_tag = (
        f"R{rows}_L{lanes}_G{group_size}_B{beat_bits}_K{max_k}_N{max_rows}_M{main_ram_size}{xtag}"
    )
    h.update(cfg_tag.encode("utf-8"))
    h.update(f"_bb{int(ram_wait_jitter_seed == 0)}".encode())
    if ram_init is not None:
        h.update(Path(ram_init).read_bytes())

    build_dir = (
        REPO_ROOT / "sim_build" / ".litex_sim_cache" / worker / f"{cfg_tag}_{h.hexdigest()[:12]}"
    )
    gateware_dir = build_dir / "gateware"
    vsim_bin = gateware_dir / "obj_dir" / "Vsim"
    csr_json_path = build_dir / "csr.json"

    uart_port, eb_port = _alloc_free_tcp_ports(2)

    if not vsim_bin.exists() or not csr_json_path.exists():
        build_dir.mkdir(parents=True, exist_ok=True)
        soc = SetunSimSoC(
            with_accel_stub=True,
            with_ternary_accel=True,
            with_uartbone=True,
            accel_rows=rows,
            accel_lanes=lanes,
            accel_group_size=group_size,
            accel_beat_bits=beat_bits,
            accel_max_k=max_k,
            accel_max_rows=max_rows,
            ram_init=ram_init,
            cpu_type=None,
            integrated_rom_size=0,
            integrated_main_ram_size=main_ram_size,
            ram_wait_jitter_seed=ram_wait_jitter_seed,
            bus_bursting=(ram_wait_jitter_seed == 0),
        )
        sim_config = SimConfig()
        sim_config.add_clocker("sys_clk", freq_hz=soc.clk_freq)
        sim_config.add_module("serial2tcp", "serial", args={"port": str(uart_port)})
        builder = Builder(
            soc,
            output_dir=str(build_dir),
            csr_json=str(csr_json_path),
            compile_software=False,
            compile_gateware=True,
        )
        builder.build(sim_config=sim_config, run=False)
        if rand_reset_seed is not None:
            (gateware_dir / "rand_reset_init.cpp").write_text(_RAND_RESET_CPP, "utf-8")
            with (gateware_dir / "variables.mak").open("a", encoding="utf-8") as vf:
                vf.write(
                    "\nUSER_CPP_SRCS += rand_reset_init.cpp\n"
                    "INC_DIR += --x-initial unique --x-assign unique\n"
                )
        build_env = dict(os.environ)
        build_env["JOBS"] = "1"
        subprocess.run(
            ["bash", "build_sim.sh"],
            cwd=str(gateware_dir),
            env=build_env,
            check=True,
        )
    else:
        # Update only serial2tcp port in cached sim_config.js without recompiling Vsim C++
        sim_cfg_js = gateware_dir / "sim_config.js"
        cfg_list = json.loads(sim_cfg_js.read_text(encoding="utf-8"))
        for mod in cfg_list:
            if isinstance(mod, dict) and mod.get("module") == "serial2tcp":
                mod["args"]["port"] = str(uart_port)
        sim_cfg_js.write_text(json.dumps(cfg_list, indent=4), encoding="utf-8")

    vsim_proc: subprocess.Popen | None = None
    srv_proc: subprocess.Popen | None = None
    client: RemoteClient | None = None
    try:
        vsim_env = dict(os.environ)
        if rand_reset_seed is not None:
            vsim_env["SETUN_SIM_SEED"] = str(rand_reset_seed)
        vsim_proc = subprocess.Popen(
            [str(vsim_bin)],
            cwd=str(gateware_dir),
            env=vsim_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        _wait_tcp_listening(uart_port, vsim_proc, timeout_s=20.0)

        srv_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "litex.tools.litex_server",
                "--uart",
                "--uart-port",
                f"socket://127.0.0.1:{uart_port}",
                "--bind-ip",
                "127.0.0.1",
                "--bind-port",
                str(eb_port),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        _wait_tcp_listening(eb_port, srv_proc, timeout_s=15.0)

        client = RemoteClient(host="127.0.0.1", port=eb_port, timeout=5.0)
        client.open()
        layout = CSRLayout(csr_json_path)
        yield AccelDriver(AsyncAccelDriver(EtherboneBackend(client), csr_layout=layout))
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        _terminate_proc(srv_proc)
        _terminate_proc(vsim_proc)


_EB_PKT_HDR = b"\x4e\x6f\x10\x44\x00\x00\x00\x00"
_EB_PROBE_REQ = b"\x4e\x6f\x11\x44\x00\x00\x00\x00\x00\x00\x00\x00"
_UARTBONE_CMD_WRITE_INCR = 0x01
_UARTBONE_CMD_READ_INCR = 0x02


def _encode_eb_write(addr: int, words: Sequence[int]) -> bytes:
    cnt = len(words)
    hdr = _EB_PKT_HDR + struct.pack(">BBBB", 0x00, 0x0F, cnt, 0)
    body = struct.pack(f">I{cnt}I", addr & 0xFFFF_FFFF, *(int(w) & 0xFFFF_FFFF for w in words))
    return hdr + body


def _encode_eb_read(read_id: int, addr: int, count: int) -> bytes:
    hdr = _EB_PKT_HDR + struct.pack(">BBBB", 0x00, 0x0F, 0, count)
    addrs = [(addr + 4 * i) & 0xFFFF_FFFF for i in range(count)]
    return hdr + struct.pack(f">I{count}I", read_id & 0xFFFF_FFFF, *addrs)


def _decode_eb_reply(raw: bytes, expected_count: int) -> tuple[int, list[int]]:
    min_len = 16 + 4 * expected_count
    if len(raw) < min_len or raw[:2] != b"\x4e\x6f":
        raise RuntimeError(
            f"[setun.runtime.driver] malformed Etherbone reply "
            f"({len(raw)} B, expected >= {min_len} B)."
        )
    wcount = raw[10]
    if wcount != expected_count:
        raise RuntimeError(
            f"[setun.runtime.driver] Etherbone wcount mismatch "
            f"(expected {expected_count}, got {wcount})."
        )
    unpacked = struct.unpack(f">I{wcount}I", raw[12 : 16 + 4 * wcount])
    return int(unpacked[0]), [int(w) for w in unpacked[1:]]


class StdlibEtherboneClient:
    """Zero-dependency LiteX Etherbone client over UDP (`udp://`) or TCP (`eb-tcp://`)."""

    def __init__(
        self,
        host: str = "192.168.1.50",
        port: int = 1234,
        *,
        tcp: bool = False,
        timeout: float = 1.0,
        retries: int = 5,
        probe: bool = True,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.tcp = tcp
        self.timeout = float(timeout)
        self.retries = max(1, int(retries))
        self.probe_on_open = probe and not tcp
        self._sock: socket.socket | None = None
        self._read_id = 0

    def open(self) -> None:
        if self._sock is not None:
            return
        if self.tcp:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(self.timeout)
            sock.connect((self.host, self.port))
            self._sock = sock
            return

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(self.timeout)
        if self.host not in ("127.0.0.1", "localhost"):
            try:
                sock.bind(("", self.port))
            except OSError:
                sock.bind(("", 0))
        else:
            sock.bind(("127.0.0.1", 0))
        self._sock = sock

        if self.probe_on_open:
            for _ in range(self.retries):
                try:
                    sock.sendto(_EB_PROBE_REQ, (self.host, self.port))
                    reply, _ = sock.recvfrom(8192)
                    if len(reply) >= 8 and reply[:2] == b"\x4e\x6f" and ((reply[2] >> 1) & 1) == 1:
                        return
                except TimeoutError:
                    continue
            self.close()
            raise TimeoutError(
                f"[setun.runtime.driver] Etherbone UDP probe timed out at {self.host}:{self.port}."
            )

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def _recv_exact_tcp(self, n_bytes: int) -> bytes:
        assert self._sock is not None
        buf = bytearray()
        while len(buf) < n_bytes:
            chunk = self._sock.recv(n_bytes - len(buf))
            if not chunk:
                raise ConnectionError(
                    "[setun.runtime.driver] Etherbone TCP peer closed connection."
                )
            buf.extend(chunk)
        return bytes(buf)

    def write(self, addr: int, datas: int | Sequence[int]) -> None:
        assert self._sock is not None
        words = [datas] if isinstance(datas, int) else list(datas)
        pkt = _encode_eb_write(addr, words)
        if self.tcp:
            self._sock.sendall(pkt)
        else:
            self._sock.sendto(pkt, (self.host, self.port))

    def read(self, addr: int, length: int | None = None) -> int | list[int]:
        assert self._sock is not None
        cnt = 1 if length is None else int(length)
        if self.tcp:
            self._read_id = (self._read_id + 1) & 0xFFFF_FFFF
            self._sock.sendall(_encode_eb_read(self._read_id, addr, cnt))
            hdr = self._recv_exact_tcp(12)
            wcount, rcount = hdr[10], hdr[11]
            rem = (4 * wcount + 4 if wcount else 0) + (4 * (rcount + 1) if rcount else 0)
            body = self._recv_exact_tcp(rem)
            ret_id, words = _decode_eb_reply(hdr + body, cnt)
            if ret_id != self._read_id:
                raise RuntimeError(
                    f"[setun.runtime.driver] Etherbone TCP id mismatch "
                    f"(0x{ret_id:08x} != 0x{self._read_id:08x})."
                )
            return words[0] if length is None else words

        for _ in range(self.retries):
            self._read_id = (self._read_id + 1) & 0xFFFF_FFFF
            self._sock.sendto(_encode_eb_read(self._read_id, addr, cnt), (self.host, self.port))
            while True:
                try:
                    raw, _ = self._sock.recvfrom(8192)
                except TimeoutError:
                    break
                ret_id, words = _decode_eb_reply(raw, cnt)
                if ret_id == self._read_id:
                    return words[0] if length is None else words
        raise TimeoutError(
            f"[setun.runtime.driver] Etherbone UDP read timed out @ 0x{addr:08x} "
            f"({self.host}:{self.port})."
        )

    def write_pipelined(self, addr: int, words: Sequence[int]) -> None:
        assert self._sock is not None and self.tcp
        total = len(words)
        tx = bytearray()
        offset = 0
        while offset < total:
            chunk = [int(w) & 0xFFFF_FFFF for w in words[offset : offset + 255]]
            tx.extend(_encode_eb_write(addr + 4 * offset, chunk))
            offset += len(chunk)
        if tx:
            self._sock.sendall(tx)

    def read_pipelined(self, addr: int, count: int) -> list[int]:
        assert self._sock is not None and self.tcp
        chunks: list[tuple[int, int]] = []
        tx = bytearray()
        offset = 0
        while offset < count:
            c = min(255, count - offset)
            self._read_id = (self._read_id + 1) & 0xFFFF_FFFF
            tx.extend(_encode_eb_read(self._read_id, addr + 4 * offset, c))
            chunks.append((self._read_id, c))
            offset += c
        if not chunks:
            return []
        self._sock.sendall(tx)
        out: list[int] = []
        for exp_id, c in chunks:
            raw = self._recv_exact_tcp(16 + 4 * c)
            ret_id, words = _decode_eb_reply(raw, c)
            if ret_id != exp_id:
                raise RuntimeError(
                    f"[setun.runtime.driver] Etherbone TCP id mismatch "
                    f"(0x{ret_id:08x} != 0x{exp_id:08x})."
                )
            out.extend(words)
        return out

    def read_addrs(self, addrs: Sequence[int]) -> list[int]:
        assert self._sock is not None and self.tcp
        cnt = len(addrs)
        if cnt == 0:
            return []
        self._read_id = (self._read_id + 1) & 0xFFFF_FFFF
        hdr = _EB_PKT_HDR + struct.pack(">BBBB", 0x00, 0x0F, 0, cnt)
        pkt = hdr + struct.pack(f">I{cnt}I", self._read_id, *(int(a) & 0xFFFF_FFFF for a in addrs))
        self._sock.sendall(pkt)
        raw = self._recv_exact_tcp(16 + 4 * cnt)
        ret_id, words = _decode_eb_reply(raw, cnt)
        if ret_id != self._read_id:
            raise RuntimeError(
                f"[setun.runtime.driver] Etherbone TCP id mismatch "
                f"(0x{ret_id:08x} != 0x{self._read_id:08x})."
            )
        return words


def _uartbone_max_write_words(baudrate: int) -> int:
    if baudrate <= 0:
        raise ValueError(f"[setun.runtime.driver] baudrate must be > 0, got {baudrate}.")
    max_bytes = int(0.05 / (10.0 / float(baudrate)))
    return max(1, min(255, (max_bytes - 6) // 4))


class StdlibUARTBoneClient:
    """UARTBone master over serial (`uart:///dev/ttyUSB1`) or TCP (`uart-tcp://host:port`)."""

    def __init__(
        self,
        target: str,
        *,
        baudrate: int = 1_000_000,
        tcp_port: int | None = None,
        timeout: float = 2.0,
    ) -> None:
        self.target = target
        self.baudrate = int(baudrate)
        self.tcp_port = tcp_port
        self.timeout = float(timeout)
        self.max_write_words = _uartbone_max_write_words(self.baudrate)
        self._sock: socket.socket | None = None
        self._ser = None

    def open(self) -> None:
        if self._sock is not None or self._ser is not None:
            return
        if self.tcp_port is not None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(self.timeout)
            sock.connect((self.target, self.tcp_port))
            self._sock = sock
        else:
            import serial  # type: ignore[import-untyped]

            self._ser = serial.serial_for_url(self.target, self.baudrate, timeout=0.05)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
        if self._ser is not None:
            try:
                self._ser.close()
            finally:
                self._ser = None

    def _send_all(self, data: bytes) -> None:
        if self._sock is not None:
            self._sock.sendall(data)
            return
        assert self._ser is not None
        pos = 0
        while pos < len(data):
            pos += int(self._ser.write(data[pos:]))

    def _recv_exact(self, n_bytes: int) -> bytes:
        buf = bytearray()
        if self._sock is not None:
            while len(buf) < n_bytes:
                chunk = self._sock.recv(n_bytes - len(buf))
                if not chunk:
                    raise TimeoutError(
                        f"[setun.runtime.driver] UARTBone socket EOF ({len(buf)}/{n_bytes} B)."
                    )
                buf.extend(chunk)
            return bytes(buf)

        assert self._ser is not None
        deadline = time.monotonic() + self.timeout
        while len(buf) < n_bytes:
            chunk = self._ser.read(n_bytes - len(buf))
            if chunk:
                buf.extend(chunk)
                deadline = time.monotonic() + self.timeout
            elif time.monotonic() > deadline:
                time.sleep(0.2)
                self._ser.reset_input_buffer()
                raise TimeoutError(
                    f"[setun.runtime.driver] UARTBone serial timeout ({len(buf)}/{n_bytes} B)."
                )
        return bytes(buf)

    def write(self, addr: int, datas: int | Sequence[int]) -> None:
        words = [datas] if isinstance(datas, int) else list(datas)
        offset = 0
        total = len(words)
        while offset < total:
            cnt = min(total - offset, self.max_write_words)
            word_addr = ((addr // 4) + offset) & 0xFFFF_FFFF
            chunk = [int(w) & 0xFFFF_FFFF for w in words[offset : offset + cnt]]
            pkt = struct.pack(f">BBI{cnt}I", _UARTBONE_CMD_WRITE_INCR, cnt, word_addr, *chunk)
            self._send_all(pkt)
            offset += cnt

    def read(self, addr: int, length: int | None = None) -> int | list[int]:
        cnt = 1 if length is None else int(length)
        pkt = struct.pack(">BBI", _UARTBONE_CMD_READ_INCR, cnt, (addr // 4) & 0xFFFF_FFFF)
        self._send_all(pkt)
        raw = self._recv_exact(4 * cnt)
        words = [int(w) for w in struct.unpack(f">{cnt}I", raw)]
        return words[0] if length is None else words


def _create_board_client(board_uri: str):
    """Instantiate a stdlib board transport client from `board_uri`."""
    parsed = urlparse(board_uri)
    qs = parse_qs(parsed.query)
    timeout = float(qs.get("timeout", ["1.0"])[0])

    if parsed.scheme in ("udp", "etherbone"):
        host = parsed.hostname or "192.168.1.50"
        port = parsed.port or 1234
        probe = qs.get("probe", ["1"])[0] != "0"
        return StdlibEtherboneClient(host=host, port=port, tcp=False, timeout=timeout, probe=probe)
    if parsed.scheme == "eb-tcp":
        if not parsed.hostname or not parsed.port:
            raise ValueError(
                f"[setun.runtime.driver] eb-tcp URI requires host:port, got {board_uri!r}."
            )
        return StdlibEtherboneClient(
            host=parsed.hostname, port=parsed.port, tcp=True, timeout=timeout, probe=False
        )
    if parsed.scheme == "uart-tcp":
        if not parsed.hostname or not parsed.port:
            raise ValueError(
                f"[setun.runtime.driver] uart-tcp URI requires host:port, got {board_uri!r}."
            )
        baud = int(qs.get("baud", ["1000000"])[0])
        return StdlibUARTBoneClient(
            parsed.hostname, baudrate=baud, tcp_port=parsed.port, timeout=max(timeout, 2.0)
        )
    if parsed.scheme == "uart":
        dev = parsed.path or parsed.netloc
        if not dev:
            raise ValueError(
                "[setun.runtime.driver] uart URI requires device path "
                f"(e.g. uart:///dev/ttyUSB1), got {board_uri!r}."
            )
        baud = int(qs.get("baud", ["1000000"])[0])
        return StdlibUARTBoneClient(dev, baudrate=baud, timeout=max(timeout, 2.0))

    raise ValueError(
        f"[setun.runtime.driver] Unsupported board URI {board_uri!r}: expected scheme in "
        "('udp', 'eb-tcp', 'uart', 'uart-tcp')."
    )


@contextmanager
def _open_board_driver(
    *,
    board_uri: str | None = None,
    csr_json: Path | str | None = None,
    check_link: bool = True,
) -> Iterator[AccelDriver]:
    uri = board_uri or os.environ.get("SETUN_BOARD_URI") or DEFAULT_BOARD_URI
    csr_path = Path(csr_json or os.environ.get("SETUN_CSR_JSON") or DEFAULT_CSR_JSON)
    layout = CSRLayout(csr_path)
    if uri.startswith("devmem://"):
        from setun.runtime.devmem import open_devmem_driver

        with open_devmem_driver(uri=uri, layout=layout, check_link=check_link) as drv:
            yield drv
        return
    client = _create_board_client(uri)
    client.open()
    try:
        eb = EtherboneBackend(client, poll_sleep_s=0.0)
        drv = AccelDriver(AsyncAccelDriver(eb, csr_layout=layout))
        if check_link and "ctrl_scratch" in layout.registers:
            orig = drv.read_csr("ctrl_scratch")
            probe_val = 0x53455431  # 'SET1'
            drv.write_csr("ctrl_scratch", probe_val)
            got = drv.read_csr("ctrl_scratch")
            drv.write_csr("ctrl_scratch", orig)
            if got != probe_val:
                raise RuntimeError(
                    f"[setun.runtime.driver] Board CSR scratch probe failed on {uri}: "
                    f"wrote 0x{probe_val:08x}, read 0x{got:08x}."
                )
        yield drv
    finally:
        client.close()


def add_backend_argument(
    parser: argparse.ArgumentParser,
    *,
    default: str = "ref",
) -> None:
    """Register canonical `--backend ref|sim|board` and board link CLI flags (Task 3.3a/3.3b)."""
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default=default,
        help="Execution backend: 'ref' (golden Python), 'sim' (LiteX SimSoC), or 'board' (S3 FPGA)",
    )
    parser.add_argument(
        "--board-uri",
        type=str,
        default=None,
        help=(
            "Board transport URI for --backend board (default: $SETUN_BOARD_URI or "
            f"{DEFAULT_BOARD_URI!r}; supports udp://, eb-tcp://, uart://, uart-tcp://)"
        ),
    )
    parser.add_argument(
        "--csr-json",
        type=Path,
        default=None,
        help="Optional board csr.json override for --backend board (default: reports/csr.json)",
    )


@contextmanager
def open_backend(
    backend: str,
    *,
    rows: int = 4,
    lanes: int = 64,
    group_size: int = 128,
    beat_bits: int = 256,
    max_k: int = 2048,
    max_rows: int = 2048,
    main_ram_size: int = 0x400000,
    ram_init: Path | str | None = None,
    rand_reset_seed: int | None = None,
    ram_wait_jitter_seed: int = 0,
    board_uri: str | None = None,
    csr_json: Path | str | None = None,
) -> Iterator[AccelDriver]:
    """Open an AccelDriver session for `backend` in ('ref', 'sim', 'board')."""
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"[setun.runtime.driver:open_backend] Unsupported backend {backend!r}: "
            f"expected one of {VALID_BACKENDS}."
        )
    if backend == "board":
        with _open_board_driver(board_uri=board_uri, csr_json=csr_json) as board_drv:
            yield board_drv
        return
    if backend == "ref":
        ref_layout = (
            CSRLayout(main_ram_size_override=main_ram_size) if main_ram_size != 0x400000 else None
        )
        ref_bus = RefBusBackend(
            rows=rows,
            lanes=lanes,
            group_size=group_size,
            beat_bits=beat_bits,
            max_k=max_k,
            max_rows=max_rows,
            csr_layout=ref_layout,
        )
        if ram_init is not None:
            init_raw = Path(ram_init).read_bytes()
            ref_bus._ram[: len(init_raw)] = init_raw
        yield AccelDriver(AsyncAccelDriver(ref_bus, csr_layout=ref_bus.layout))
        return

    with _open_litex_sim_driver(
        rows=rows,
        lanes=lanes,
        group_size=group_size,
        beat_bits=beat_bits,
        max_k=max_k,
        max_rows=max_rows,
        main_ram_size=main_ram_size,
        ram_init=ram_init,
        rand_reset_seed=rand_reset_seed,
        ram_wait_jitter_seed=ram_wait_jitter_seed,
    ) as sim_drv:
        yield sim_drv
