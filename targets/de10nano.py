"""Terasic DE10-Nano (Intel Cyclone V SE 5CSEBA6U23I7) LiteX target (Tasks 6.2, 6.3 & 7.3c).

Hardware bring-up contract (Cyclone V HPS DDR3):
  1. U-Boot must initialize the 1 GiB HPS DDR3 controller and run `bridge_enable_handoff`
     (or Linux must clear `fpga2sdram` reset) before `TernaryAccel` issues DMA bursts.
  2. Boot Linux with `mem=512M` so physical DDR `0x2000_0000..0x3FFF_FFFF` (`512 MiB`) is
     reserved exclusively for Setun's `.ttape` arena and DMA buffers.
"""

from __future__ import annotations

from litex.build.altera import AlteraPlatform
from litex.build.generic_platform import IOStandard, Pins, Subsignal
from litex.soc.cores.clock import CycloneVPLL
from litex.soc.integration.soc import SoCRegion
from litex.soc.integration.soc_core import SoCCore
from migen import ClockDomain, Module
from migen.genlib.resetsync import AsyncResetSynchronizer

from setun.soc.bridges import WishboneBurstToAvalonMM, attach_ternary_accel

_DE10NANO_IO = [
    ("clk50", 0, Pins("V11"), IOStandard("3.3-V LVTTL")),
    ("rst_n", 0, Pins("AH17"), IOStandard("3.3-V LVTTL")),
    (
        "serial",
        0,
        Subsignal("tx", Pins("AG13")),
        Subsignal("rx", Pins("AF13")),
        IOStandard("3.3-V LVTTL"),
    ),
    ("user_led", 0, Pins("W15"), IOStandard("3.3-V LVTTL")),
]


class DE10NanoPlatform(AlteraPlatform):
    default_clk_name = "clk50"
    default_clk_period = 1e9 / 50e6
    create_rbf = False

    def __init__(self) -> None:
        super().__init__("5CSEBA6U23I7", _DE10NANO_IO, toolchain="quartus")


class _DE10NanoCRG(Module):
    def __init__(self, platform: DE10NanoPlatform, sys_clk_freq: int) -> None:
        self.clock_domains.cd_sys = ClockDomain()
        clk50 = platform.request("clk50")
        rst_n = platform.request("rst_n")

        self.submodules.pll = pll = CycloneVPLL(speedgrade="-I7")
        self.comb += pll.reset.eq(~rst_n)
        pll.register_clkin(clk50, 50e6)
        pll.create_clkout(self.cd_sys, sys_clk_freq, with_reset=False)
        self.specials += AsyncResetSynchronizer(self.cd_sys, ~rst_n | ~pll.locked)
        platform.add_period_constraint(clk50, 1e9 / 50e6)
        platform.add_period_constraint(self.cd_sys.clk, 1e9 / sys_clk_freq)


class SetunDE10NanoSoC(SoCCore):
    def __init__(
        self,
        sys_clk_freq: int = int(100e6),
        accel_rows: int = 4,
        accel_lanes: int = 64,
        accel_group_size: int = 128,
        accel_beat_bits: int = 256,
        accel_max_k: int = 2048,
        accel_max_rows: int = 2048,
        uartbone_baudrate: int = 1_000_000,
    ) -> None:
        platform = DE10NanoPlatform()
        super().__init__(
            platform=platform,
            clk_freq=sys_clk_freq,
            cpu_type=None,
            integrated_rom_size=0,
            integrated_sram_size=0,
            integrated_main_ram_size=0,
            with_uart=False,
            csr_data_width=32,
            bus_bursting=True,
            ident="Setun DE10-Nano SoC",
            ident_version=False,
        )
        self.submodules.crg = _DE10NanoCRG(platform, sys_clk_freq)
        self.submodules.hps_ddr = WishboneBurstToAvalonMM(
            address_bits=28,
            instantiate_hps_macro=True,
        )
        self.bus.add_slave(
            "main_ram",
            self.hps_ddr.bus,
            SoCRegion(origin=0x40000000, size=0x40000000, mode="rwx"),
        )
        self.add_uartbone(baudrate=uartbone_baudrate)
        attach_ternary_accel(
            self,
            rows=accel_rows,
            lanes=accel_lanes,
            group_size=accel_group_size,
            beat_bits=accel_beat_bits,
            max_k=accel_max_k,
            max_rows=accel_max_rows,
        )
