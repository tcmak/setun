"""Generic Linux /dev/mem mmap transport for heterogeneous SoC FPGAs (Task 7.3c / ADR-016).

Parameterized strictly by `devmem://` URI query arguments and `csr.json` so zero vendor
or board physical addresses are hardcoded in `setun/runtime/`:
  Example (DE10-Nano Cortex-A9 HPS lwhps2fpga + upper 512 MiB reserved DDR3):
    devmem:///dev/mem?csr_phys=0xff200000&ram_phys=0x20000000&ram_size=0x20000000
"""

from __future__ import annotations

import copy
import mmap
import os
import stat
import struct
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from setun.runtime.driver import AccelDriver, AsyncAccelDriver, CSRLayout


def _parse_int_param(params: dict[str, list[str]], key: str, default: int | None = None) -> int:
    vals = params.get(key)
    if not vals:
        if default is not None:
            return default
        raise ValueError(
            f"[setun.runtime.devmem] Missing required query parameter {key!r} in devmem:// URI."
        )
    return int(vals[0], 0)


class DevMemBusBackend:
    """Zero-copy mmap AsyncBusBackend mapping SoC CSRs and reserved physical DDR."""

    def __init__(
        self,
        dev_path: Path,
        *,
        csr_phys: int,
        csr_size: int,
        ram_phys: int,
        ram_size: int,
        soc_csr_base: int = 0x0000_0000,
        soc_ram_base: int = 0x4000_0000,
    ) -> None:
        if csr_size <= 0 or ram_size <= 0:
            raise ValueError("[setun.runtime.devmem] csr_size and ram_size must be > 0.")
        self.dev_path = dev_path
        self.soc_csr_base = soc_csr_base
        self.csr_size = csr_size
        self.soc_ram_base = soc_ram_base
        self.ram_size = ram_size

        st_mode = os.stat(dev_path).st_mode
        flags = os.O_RDWR | (os.O_SYNC if stat.S_ISCHR(st_mode) else 0)
        self._fd: int | None = os.open(dev_path, flags)
        try:
            self._csr_mm = mmap.mmap(
                self._fd, length=csr_size, access=mmap.ACCESS_WRITE, offset=csr_phys
            )
            self._ram_mm = mmap.mmap(
                self._fd, length=ram_size, access=mmap.ACCESS_WRITE, offset=ram_phys
            )
        except Exception:
            os.close(self._fd)
            self._fd = None
            raise

    def close(self) -> None:
        if hasattr(self, "_ram_mm") and not self._ram_mm.closed:
            self._ram_mm.close()
        if hasattr(self, "_csr_mm") and not self._csr_mm.closed:
            self._csr_mm.close()
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def _resolve_window(self, addr: int, nbytes: int) -> tuple[mmap.mmap, int]:
        if addr & 0x3:
            raise ValueError(f"[setun.runtime.devmem] Unaligned 32-bit bus address 0x{addr:08x}.")
        if self.soc_ram_base <= addr and (addr + nbytes) <= (self.soc_ram_base + self.ram_size):
            return self._ram_mm, addr - self.soc_ram_base
        if self.soc_csr_base <= addr and (addr + nbytes) <= (self.soc_csr_base + self.csr_size):
            return self._csr_mm, addr - self.soc_csr_base
        raise ValueError(
            f"[setun.runtime.devmem] Address range [0x{addr:08x}, 0x{addr + nbytes:08x}) "
            "outside mapped CSR and DDR windows."
        )

    async def read32(self, addr: int) -> int:
        mm, off = self._resolve_window(addr, 4)
        return int(struct.unpack_from("<I", mm, off)[0])

    async def write32(self, addr: int, value: int) -> None:
        mm, off = self._resolve_window(addr, 4)
        struct.pack_into("<I", mm, off, value & 0xFFFFFFFF)

    async def read_words(self, addr: int, count: int) -> list[int]:
        if count <= 0:
            return []
        mm, off = self._resolve_window(addr, count * 4)
        return list(struct.unpack_from(f"<{count}I", mm, off))

    async def write_bytes(self, addr: int, data: bytes | bytearray | memoryview) -> None:
        mv = memoryview(data).cast("B")
        n = len(mv)
        if n == 0:
            return
        mm, off = self._resolve_window(addr, n)
        mm[off : off + n] = mv

    async def write_words(self, addr: int, words: Sequence[int]) -> None:
        n = len(words)
        if n == 0:
            return
        mm, off = self._resolve_window(addr, n * 4)
        struct.pack_into(f"<{n}I", mm, off, *(w & 0xFFFFFFFF for w in words))


@contextmanager
def open_devmem_driver(
    *,
    uri: str,
    layout: CSRLayout,
    check_link: bool = True,
) -> Iterator[AccelDriver]:
    """Open an AccelDriver backed by DevMemBusBackend from a `devmem://` URI."""
    parsed = urlparse(uri)
    if parsed.scheme != "devmem" or not parsed.path:
        raise ValueError(f"[setun.runtime.devmem] Invalid devmem URI: {uri!r}")
    params = parse_qs(parsed.query, strict_parsing=False)
    csr_phys = _parse_int_param(params, "csr_phys")
    ram_phys = _parse_int_param(params, "ram_phys")
    csr_size = _parse_int_param(params, "csr_size", 0x10000)
    ram_size = _parse_int_param(params, "ram_size", layout.main_ram_size)

    eff_layout = copy.copy(layout)
    eff_layout.main_ram_size = ram_size

    backend = DevMemBusBackend(
        Path(parsed.path),
        csr_phys=csr_phys,
        csr_size=csr_size,
        ram_phys=ram_phys,
        ram_size=ram_size,
        soc_ram_base=eff_layout.main_ram_base,
    )
    try:
        drv = AccelDriver(AsyncAccelDriver(backend, csr_layout=eff_layout))
        if check_link and "ctrl_scratch" in eff_layout.registers:
            orig = drv.read_csr("ctrl_scratch")
            probe_val = 0x53455431
            drv.write_csr("ctrl_scratch", probe_val)
            got = drv.read_csr("ctrl_scratch")
            drv.write_csr("ctrl_scratch", orig)
            if got != probe_val:
                raise RuntimeError(
                    f"[setun.runtime.devmem] CSR scratch probe failed on {uri}: "
                    f"wrote 0x{probe_val:08x}, read 0x{got:08x}."
                )
        yield drv
    finally:
        backend.close()
