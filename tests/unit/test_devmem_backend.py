"""Unit tests for generic Linux /dev/mem mmap BusBackend (Task 7.3c / ADR-016)."""

from __future__ import annotations

import asyncio
import mmap
from pathlib import Path

import pytest

from setun.runtime.devmem import DevMemBusBackend, open_devmem_driver
from setun.runtime.driver import CSRLayout, open_backend


def test_devmem_backend_end_to_end_and_guards(tmp_path: Path) -> None:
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

        # Exercise empty read_words / write_words + unaligned & out-of-range guards
        bus = drv.async_driver.backend
        assert asyncio.run(bus.read_words(base, 0)) == []
        asyncio.run(bus.write_words(base, []))
        with pytest.raises(ValueError, match="Unaligned"):
            asyncio.run(bus.read32(base + 1))
        with pytest.raises(ValueError, match="outside mapped"):
            asyncio.run(bus.read32(0x2000_0000))

    # Validation guards
    layout = CSRLayout()
    with pytest.raises(ValueError, match="Invalid devmem URI"):
        with open_devmem_driver(uri="udp://127.0.0.1:1234", layout=layout):
            pass
    with pytest.raises(ValueError, match="Missing required query parameter"):
        with open_devmem_driver(uri=f"devmem://{fake_mem}?csr_phys=0x0", layout=layout):
            pass
    with pytest.raises(ValueError, match="must be > 0"):
        DevMemBusBackend(fake_mem, csr_phys=0, csr_size=0, ram_phys=ram_phys, ram_size=ram_size)
