"""Terasic DE10-Nano (Intel Cyclone V SE 5CSEBA6U23I7) LiteX target (Tasks 6.2, 6.3, 7.3c & 7.3d).

Hardware bring-up contract (Cyclone V HPS DDR3 + lwhps2fpga):
  1. U-Boot must initialize the 1 GiB HPS DDR3 controller and run `bridge_enable_handoff`
     (enabling `lwhps2fpga` at `0xFF20_0000` and `fpga2sdram`) before `TernaryAccel` runs.
  2. Boot Linux with `mem=512M` so physical DDR `0x2000_0000..0x3FFF_FFFF` (`512 MiB`) is
     reserved exclusively for Setun's `.ttape` arena and DMA buffers (`base_word_offset`
     `0x0800_0000`
     maps SoC `0x4000_0000..0x5FFF_FFFF` 1:1 to physical DDR `0x2000_0000..0x3FFF_FFFF`).
  3. Host runtime connects on the Cortex-A9 via zero-wire `/dev/mem` (`DevMemBusBackend`):
     `devmem:///dev/mem?csr_phys=0xff200000&ram_phys=0x20000000&ram_size=0x20000000`
"""

from __future__ import annotations

from litex.build.altera import AlteraPlatform
from litex.build.generic_platform import IOStandard, Pins, Subsignal
from litex.soc.cores.clock import CycloneVPLL
from litex.soc.integration.soc import SoCRegion
from litex.soc.integration.soc_core import SoCCore
from migen import ClockDomain, ClockSignal, Constant, Instance, Module, ResetSignal, Signal
from migen.genlib.resetsync import AsyncResetSynchronizer

from setun.soc.bridges import (
    AvalonMMSlaveToWishboneMaster,
    WishboneBurstToAvalonMM,
    attach_ternary_accel,
)

DE10NANO_HPS_DDR_PHYS_BASE = 0x2000_0000
DE10NANO_HPS_DDR_SIZE_BYTES = 0x2000_0000
DE10NANO_HPS_DDR_WORD_OFFSET = DE10NANO_HPS_DDR_PHYS_BASE >> 2
DE10NANO_HPS_DDR_WINDOW_WORDS = DE10NANO_HPS_DDR_SIZE_BYTES >> 2
DE10NANO_LWHPS_PHYS_BASE = 0xFF20_0000
DE10NANO_LWHPS_ADDR_BITS = 16

_DE10NANO_BASE_IO = [
    ("clk50", 0, Pins("V11"), IOStandard("3.3-V LVTTL")),
    ("rst_n", 0, Pins("AH17"), IOStandard("3.3-V LVTTL")),
    ("user_led", 0, Pins("W15"), IOStandard("3.3-V LVTTL")),
]

_DE10NANO_UART_IO = [
    (
        "serial",
        0,
        Subsignal("tx", Pins("AG13")),
        Subsignal("rx", Pins("AF13")),
        IOStandard("3.3-V LVTTL"),
    ),
]

_DE10NANO_HPS_CONDUIT_IO = [
    (
        "hps_bridges",
        0,
        Subsignal("sys_clk_out", Pins(1)),
        Subsignal("sys_rst_n_out", Pins(1)),
        Subsignal("f2sdram_address", Pins(28)),
        Subsignal("f2sdram_burstcount", Pins(8)),
        Subsignal("f2sdram_byteenable", Pins(4)),
        Subsignal("f2sdram_read", Pins(1)),
        Subsignal("f2sdram_write", Pins(1)),
        Subsignal("f2sdram_writedata", Pins(32)),
        Subsignal("f2sdram_readdata", Pins(32)),
        Subsignal("f2sdram_readdatavalid", Pins(1)),
        Subsignal("f2sdram_waitrequest", Pins(1)),
        Subsignal("lwhps_address", Pins(DE10NANO_LWHPS_ADDR_BITS)),
        Subsignal("lwhps_byteenable", Pins(4)),
        Subsignal("lwhps_read", Pins(1)),
        Subsignal("lwhps_write", Pins(1)),
        Subsignal("lwhps_writedata", Pins(32)),
        Subsignal("lwhps_readdata", Pins(32)),
        Subsignal("lwhps_readdatavalid", Pins(1)),
        Subsignal("lwhps_waitrequest", Pins(1)),
    ),
]


class DE10NanoPlatform(AlteraPlatform):
    default_clk_name = "clk50"
    default_clk_period = 1e9 / 50e6
    create_rbf = True

    def __init__(self, *, with_uartbone: bool = False, expose_hps_ios: bool = False) -> None:
        ios = list(_DE10NANO_BASE_IO)
        if with_uartbone:
            ios.extend(_DE10NANO_UART_IO)
        if expose_hps_ios:
            ios.extend(_DE10NANO_HPS_CONDUIT_IO)
        super().__init__("5CSEBA6U23I7", ios, toolchain="quartus")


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
        accel_max_k: int = 4096,
        accel_max_rows: int = 4096,
        with_lwhps2fpga: bool = True,
        with_uartbone: bool = False,
        uartbone_baudrate: int = 1_000_000,
        expose_hps_ios: bool = False,
    ) -> None:
        if not with_lwhps2fpga and not with_uartbone:
            raise ValueError(
                "[targets.de10nano] At least one host CSR bridge "
                "(with_lwhps2fpga or with_uartbone) must be enabled."
            )
        platform = DE10NanoPlatform(with_uartbone=with_uartbone, expose_hps_ios=expose_hps_ios)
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
            base_word_offset=DE10NANO_HPS_DDR_WORD_OFFSET,
            window_words=DE10NANO_HPS_DDR_WINDOW_WORDS,
            instantiate_hps_macro=False,
        )
        self.bus.add_slave(
            "main_ram",
            self.hps_ddr.bus,
            SoCRegion(
                origin=0x40000000,
                size=DE10NANO_HPS_DDR_SIZE_BYTES,
                mode="rwx",
            ),
        )

        lw_addr = Signal(DE10NANO_LWHPS_ADDR_BITS)
        lw_be = Signal(4)
        lw_rd = Signal()
        lw_wr = Signal()
        lw_wdata = Signal(32)
        lw_rdata = Signal(32)
        lw_rvalid = Signal()
        lw_waitreq = Signal()

        if with_lwhps2fpga:
            self.submodules.lwhps_csr = lwhps = AvalonMMSlaveToWishboneMaster(
                address_bits=DE10NANO_LWHPS_ADDR_BITS,
                soc_base_addr=0x0000_0000,
            )
            self.bus.add_master(name="lwhps2fpga", master=lwhps.wb)
            self.comb += [
                lwhps.av_addr.eq(lw_addr),
                lwhps.av_byteenable.eq(lw_be),
                lwhps.av_read.eq(lw_rd),
                lwhps.av_write.eq(lw_wr),
                lwhps.av_wdata.eq(lw_wdata),
                lw_rdata.eq(lwhps.av_rdata),
                lw_rvalid.eq(lwhps.av_rvalid),
                lw_waitreq.eq(lwhps.av_waitreq),
            ]
        else:
            self.comb += [
                lw_rdata.eq(Constant(0, 32)),
                lw_rvalid.eq(0),
                lw_waitreq.eq(0),
            ]

        if with_uartbone:
            self.add_uartbone(baudrate=uartbone_baudrate)

        if expose_hps_ios:
            pads = platform.request("hps_bridges")
            self.comb += [
                pads.sys_clk_out.eq(ClockSignal("sys")),
                pads.sys_rst_n_out.eq(~ResetSignal("sys")),
                pads.f2sdram_address.eq(self.hps_ddr.av_addr),
                pads.f2sdram_burstcount.eq(self.hps_ddr.av_burstcount),
                pads.f2sdram_byteenable.eq(self.hps_ddr.av_byteenable),
                pads.f2sdram_read.eq(self.hps_ddr.av_read),
                pads.f2sdram_write.eq(self.hps_ddr.av_write),
                pads.f2sdram_writedata.eq(self.hps_ddr.av_wdata),
                self.hps_ddr.av_rdata.eq(pads.f2sdram_readdata),
                self.hps_ddr.av_rvalid.eq(pads.f2sdram_readdatavalid),
                self.hps_ddr.av_waitreq.eq(pads.f2sdram_waitrequest),
                lw_addr.eq(pads.lwhps_address),
                lw_be.eq(pads.lwhps_byteenable),
                lw_rd.eq(pads.lwhps_read),
                lw_wr.eq(pads.lwhps_write),
                lw_wdata.eq(pads.lwhps_writedata),
                pads.lwhps_readdata.eq(lw_rdata),
                pads.lwhps_readdatavalid.eq(lw_rvalid),
                pads.lwhps_waitrequest.eq(lw_waitreq),
            ]
        else:
            self.specials += Instance(
                "setun_cyclonev_hps",
                i_clk_clk=ClockSignal("sys"),
                i_reset_reset_n=~ResetSignal("sys"),
                i_f2h_sdram0_data_address=self.hps_ddr.av_addr,
                i_f2h_sdram0_data_burstcount=self.hps_ddr.av_burstcount,
                i_f2h_sdram0_data_byteenable=self.hps_ddr.av_byteenable,
                i_f2h_sdram0_data_read=self.hps_ddr.av_read,
                i_f2h_sdram0_data_write=self.hps_ddr.av_write,
                i_f2h_sdram0_data_writedata=self.hps_ddr.av_wdata,
                o_f2h_sdram0_data_readdata=self.hps_ddr.av_rdata,
                o_f2h_sdram0_data_readdatavalid=self.hps_ddr.av_rvalid,
                o_f2h_sdram0_data_waitrequest=self.hps_ddr.av_waitreq,
                o_h2f_lw_avmm_address=lw_addr,
                o_h2f_lw_avmm_byteenable=lw_be,
                o_h2f_lw_avmm_read=lw_rd,
                o_h2f_lw_avmm_write=lw_wr,
                o_h2f_lw_avmm_writedata=lw_wdata,
                i_h2f_lw_avmm_readdata=lw_rdata,
                i_h2f_lw_avmm_readdatavalid=lw_rvalid,
                i_h2f_lw_avmm_waitrequest=lw_waitreq,
            )

        accel = attach_ternary_accel(
            self,
            rows=accel_rows,
            lanes=accel_lanes,
            group_size=accel_group_size,
            beat_bits=accel_beat_bits,
            max_k=accel_max_k,
            max_rows=accel_max_rows,
        )
        user_led = platform.request("user_led", 0)
        self.comb += user_led.eq((~ResetSignal("sys")) ^ accel.status.fields.busy)
