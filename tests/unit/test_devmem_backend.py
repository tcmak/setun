"""Unit tests for generic Linux /dev/mem mmap BusBackend (Task 7.3c / ADR-016)."""

from __future__ import annotations

import asyncio
import mmap
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from setun.ref.format import _load_fast_fnv1a
from setun.runtime.devmem import DevMemBusBackend, open_devmem_driver
from setun.runtime.driver import CSRLayout, RefBusBackend, open_backend


def test_devmem_backend_full_coverage_and_guards(tmp_path: Path) -> None:
    page = mmap.ALLOCATIONGRANULARITY
    csr_phys = 0
    ram_phys = max(0x10000, page)
    ram_size = max(0x20000, page)

    fake_mem = tmp_path / "fake_devmem.bin"
    fake_mem.write_bytes(b"\x00" * (ram_phys + ram_size))

    uri = (
        f"devmem://{fake_mem}?csr_phys=0x{csr_phys:x}&csr_size=0x10000"
        f"&ram_phys=0x{ram_phys:x}&ram_size=0x{ram_size:x}"
    )
    with open_backend("board", board_uri=uri) as drv:
        drv.write_csr("ctrl_scratch", 0xA5A55A5A)
        assert drv.read_csr("ctrl_scratch") == 0xA5A55A5A

        payload = b"Setun DE10-Nano /dev/mem zero-copy burst test!!" + b"\x00"
        base = drv.main_ram_base + 0x100
        drv.dma_write(base, payload)
        assert drv.dma_read(base, len(payload)) == payload

        # Exercise empty & non-empty write_bytes / write_words / read_words + error guards
        bus = drv.async_driver.backend
        assert asyncio.run(bus.read_words(base, 0)) == []
        asyncio.run(bus.write_bytes(base, b""))
        asyncio.run(bus.write_words(base, []))
        asyncio.run(bus.write_words(base, [0x11223344, 0xCAFEBABE]))
        assert asyncio.run(bus.read_words(base, 2)) == [0x11223344, 0xCAFEBABE]

        with pytest.raises(ValueError, match="Unaligned"):
            asyncio.run(bus.read32(base + 1))
        with pytest.raises(ValueError, match="outside mapped"):
            asyncio.run(bus.read32(0x2000_0000))

    # Exercise mmap failure fd-cleanup path (file smaller than requested mmap window)
    tiny_file = tmp_path / "tiny.bin"
    tiny_file.write_bytes(b"\x00" * 64)
    with pytest.raises(ValueError):
        DevMemBusBackend(
            tiny_file, csr_phys=0, csr_size=0x10000, ram_phys=ram_phys, ram_size=ram_size
        )

    # Exercise ctrl_scratch link-probe mismatch RuntimeError
    layout = CSRLayout()
    with (
        patch.object(DevMemBusBackend, "read32", new=AsyncMock(return_value=0xDEADBEEF)),
        pytest.raises(RuntimeError, match="CSR scratch probe failed"),
    ):
        with open_devmem_driver(uri=uri, layout=layout, check_link=True):
            pass

    # Exercise URI & constructor validation guards
    with pytest.raises(ValueError, match="Invalid devmem URI"):
        with open_devmem_driver(uri="udp://127.0.0.1:1234", layout=layout):
            pass
    with pytest.raises(ValueError, match="Missing required query parameter"):
        with open_devmem_driver(uri=f"devmem://{fake_mem}?csr_phys=0x0", layout=layout):
            pass
    with pytest.raises(ValueError, match="must be > 0"):
        DevMemBusBackend(fake_mem, csr_phys=0, csr_size=0, ram_phys=ram_phys, ram_size=ram_size)

    # Keep RefBusBackend.write_words & fresh _load_fast_fnv1a compile path covered
    rb = RefBusBackend()
    asyncio.run(rb.write_words(rb.layout.main_ram_base, [0x12345678, 0x9ABCDEF0]))
    assert asyncio.run(rb.read_words(rb.layout.main_ram_base, 2)) == [0x12345678, 0x9ABCDEF0]
    fresh = _load_fast_fnv1a(cache_dir=tmp_path / "fnv_compile_cov")
    assert fresh is not None
