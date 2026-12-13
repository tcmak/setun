"""Reproducible FPGA gateware/bitstream builder and STA timing gate (Tasks 6.2, 6.3 & 7.3d)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from litex.soc.integration.builder import Builder
from migen.fhdl.bitcontainer import value_bits_sign
from migen.fhdl.structure import wrap

from targets.de10nano import SetunDE10NanoSoC
from targets.ecpix5 import SetunECPIX5SoC

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"
ARCHIVE_ROOT = REPO_ROOT / "build" / "fpga" / "archive"


def _write_cyclonev_yosys_shims(gw: Path, soc: SetunDE10NanoSoC) -> Path:
    pll_params: list[str] = []
    pll_ports: list[str] = []
    for k, v in sorted(soc.crg.pll.params.items()):
        if k.startswith("p_"):
            pll_params.append(f"parameter {k[2:]} = 0")
        elif k.startswith(("i_", "o_")):
            d = "input" if k.startswith("i_") else "output"
            w = max(1, int(value_bits_sign(wrap(v))[0]))
            pll_ports.append(f"{d} [{w - 1}:0] {k[2:]}")
    shim = gw / "cyclonev_yosys_bb.v"
    shim.write_text(
        "module DFF(input d, clk, clrn, prn, output reg q);\n"
        "  always @(posedge clk or negedge clrn or negedge prn)\n"
        "    if (!clrn) q <= 1'b0; else if (!prn) q <= 1'b1; else q <= d;\n"
        "endmodule\n"
        "module DFFE(input d, clk, clrn, prn, ena, output reg q);\n"
        "  always @(posedge clk or negedge clrn or negedge prn)\n"
        "    if (!clrn) q <= 1'b0; else if (!prn) q <= 1'b1; else if (ena) q <= d;\n"
        "endmodule\n"
        f"(* blackbox *) module ALTPLL #({', '.join(pll_params)}) "
        f"({', '.join(pll_ports)}); endmodule\n"
        "(* blackbox *) module cyclonev_hps_interface_fpga2sdram(\n"
        "  input clk, read, write, input [29:0] address,\n"
        "  input [7:0] burstcount, input [3:0] byteenable,\n"
        "  input [31:0] writedata, output [31:0] readdata, output readdatavalid, waitrequest\n"
        "); endmodule\n"
        "(* blackbox *) module setun_cyclonev_hps(\n"
        "  input clk_clk, reset_reset_n,\n"
        "  input [27:0] f2h_sdram0_data_address,\n"
        "  input [7:0] f2h_sdram0_data_burstcount,\n"
        "  input [3:0] f2h_sdram0_data_byteenable,\n"
        "  input f2h_sdram0_data_read, f2h_sdram0_data_write,\n"
        "  input [31:0] f2h_sdram0_data_writedata,\n"
        "  output [31:0] f2h_sdram0_data_readdata,\n"
        "  output f2h_sdram0_data_readdatavalid, f2h_sdram0_data_waitrequest,\n"
        "  output [15:0] h2f_lw_avmm_address,\n"
        "  output [3:0] h2f_lw_avmm_byteenable,\n"
        "  output h2f_lw_avmm_read, h2f_lw_avmm_write,\n"
        "  output [31:0] h2f_lw_avmm_writedata,\n"
        "  input [31:0] h2f_lw_avmm_readdata,\n"
        "  input h2f_lw_avmm_readdatavalid, h2f_lw_avmm_waitrequest\n"
        "); endmodule\n",
        "utf-8",
    )
    return shim


def _write_de10nano_quartus_collateral(
    gw: Path,
    *,
    soc_top: str,
    soc_verilog_name: str,
    target_mhz: float,
    seed: int,
    nodsp: bool,
    with_uartbone: bool,
) -> str:
    """Emit Platform Designer Qsys script, top wrapper, SDC, and QSF for DE10-Nano Quartus flow."""
    proj = "setun_de10nano"
    qsys_tcl = gw / "create_setun_hps.tcl"
    qsys_tcl.write_text(
        "package require -exact qsys 16.0\n"
        "create_system {setun_cyclonev_hps}\n"
        "set_project_property DEVICE_FAMILY {Cyclone V}\n"
        "set_project_property DEVICE {5CSEBA6U23I7}\n"
        "add_instance clk_0 clock_source\n"
        "set_instance_parameter_value clk_0 {clockFrequency} "
        f"{{{int(round(target_mhz * 1_000_000))}}}\n"
        "set_instance_parameter_value clk_0 {clockFrequencyKnown} {1}\n"
        "add_instance hps_0 altera_hps\n"
        "set_instance_parameter_value hps_0 {MPU_EVENTS_Enable} {0}\n"
        "set_instance_parameter_value hps_0 {F2S_Width} {0}\n"
        "set_instance_parameter_value hps_0 {S2F_Width} {0}\n"
        "set_instance_parameter_value hps_0 {LWH2F_Enable} {true}\n"
        "set_instance_parameter_value hps_0 {F2SDRAM_Type} {{Avalon-MM Bidirectional}}\n"
        "set_instance_parameter_value hps_0 {F2SDRAM_Width} {32}\n"
        "set_instance_parameter_value hps_0 {MEM_VENDOR} {Micron}\n"
        "set_instance_parameter_value hps_0 {MEM_FORMAT} {DISCRETE}\n"
        "set_instance_parameter_value hps_0 {RDIMM_CONFIG} {0000000000000000}\n"
        "set_instance_parameter_value hps_0 {MEM_CLK_FREQ} {400.0}\n"
        "set_instance_parameter_value hps_0 {MEM_VOLTAGE} {1.5V DDR3}\n"
        "set_instance_parameter_value hps_0 {MEM_DQ_WIDTH} {32}\n"
        "set_instance_parameter_value hps_0 {MEM_ROW_ADDR_WIDTH} {15}\n"
        "set_instance_parameter_value hps_0 {MEM_COL_ADDR_WIDTH} {10}\n"
        "set_instance_parameter_value hps_0 {MEM_BANKADDR_WIDTH} {3}\n"
        "add_instance lw_bridge altera_avalon_mm_bridge\n"
        "set_instance_parameter_value lw_bridge {DATA_WIDTH} {32}\n"
        "set_instance_parameter_value lw_bridge {SYMBOL_WIDTH} {8}\n"
        "set_instance_parameter_value lw_bridge {ADDRESS_WIDTH} {16}\n"
        "set_instance_parameter_value lw_bridge {ADDRESS_UNITS} {WORDS}\n"
        "set_instance_parameter_value lw_bridge {MAX_BURST_SIZE} {1}\n"
        "set_instance_parameter_value lw_bridge {MAX_PENDING_RESPONSES} {1}\n"
        "add_connection clk_0.clk hps_0.h2f_lw_axi_clock\n"
        "add_connection clk_0.clk hps_0.f2h_sdram0_clock\n"
        "add_connection clk_0.clk lw_bridge.clk\n"
        "add_connection clk_0.clk_reset lw_bridge.reset\n"
        "add_connection hps_0.h2f_lw_axi_master lw_bridge.s0\n"
        "set_connection_parameter_value hps_0.h2f_lw_axi_master/lw_bridge.s0 "
        "{baseAddress} {0x0000}\n"
        "add_interface clk clock sink\n"
        "set_interface_property clk EXPORT_OF clk_0.clk_in\n"
        "add_interface reset reset sink\n"
        "set_interface_property reset EXPORT_OF clk_0.clk_in_reset\n"
        "add_interface memory conduit end\n"
        "set_interface_property memory EXPORT_OF hps_0.memory\n"
        "add_interface f2h_sdram0_data avalon slave\n"
        "set_interface_property f2h_sdram0_data EXPORT_OF hps_0.f2h_sdram0_data\n"
        "add_interface h2f_reset reset source\n"
        "set_interface_property h2f_reset EXPORT_OF hps_0.h2f_reset\n"
        "add_interface h2f_lw_avmm avalon master\n"
        "set_interface_property h2f_lw_avmm EXPORT_OF lw_bridge.m0\n"
        "save_system {setun_cyclonev_hps.qsys}\n",
        "utf-8",
    )

    uart_ports_hdr = ",\n  output wire serial_tx,\n  input wire serial_rx" if with_uartbone else ""
    uart_soc_conn = (
        ",\n    .serial_tx(serial_tx),\n    .serial_rx(serial_rx)" if with_uartbone else ""
    )
    top_v = gw / f"{proj}.v"
    top_v.write_text(
        f"module {proj} (\n"
        "  input wire clk50,\n"
        "  input wire rst_n,\n"
        "  output wire user_led0,\n"
        "  output wire [14:0] memory_mem_a,\n"
        "  output wire [2:0] memory_mem_ba,\n"
        "  output wire memory_mem_ck,\n"
        "  output wire memory_mem_ck_n,\n"
        "  output wire memory_mem_cke,\n"
        "  output wire memory_mem_cs_n,\n"
        "  output wire [3:0] memory_mem_dm,\n"
        "  output wire memory_mem_ras_n,\n"
        "  output wire memory_mem_cas_n,\n"
        "  output wire memory_mem_we_n,\n"
        "  output wire memory_mem_reset_n,\n"
        "  inout wire [31:0] memory_mem_dq,\n"
        "  inout wire [3:0] memory_mem_dqs,\n"
        "  inout wire [3:0] memory_mem_dqs_n,\n"
        "  output wire memory_mem_odt,\n"
        f"  input wire memory_oct_rzqin{uart_ports_hdr}\n"
        ");\n"
        "  wire soc_sys_clk, soc_sys_rst_n;\n"
        "  wire [27:0] f2s_addr;\n"
        "  wire [7:0] f2s_burst;\n"
        "  wire [3:0] f2s_be;\n"
        "  wire f2s_rd, f2s_wr, f2s_rvalid, f2s_waitreq;\n"
        "  wire [31:0] f2s_wdata, f2s_rdata;\n"
        "  wire [15:0] lw_addr;\n"
        "  wire [3:0] lw_be;\n"
        "  wire lw_rd, lw_wr, lw_rvalid, lw_waitreq;\n"
        "  wire [31:0] lw_wdata, lw_rdata;\n"
        f"  {soc_top} u_soc (\n"
        "    .clk50(clk50),\n"
        "    .rst_n(rst_n),\n"
        "    .user_led0(user_led0),\n"
        "    .hps_bridges_sys_clk_out(soc_sys_clk),\n"
        "    .hps_bridges_sys_rst_n_out(soc_sys_rst_n),\n"
        "    .hps_bridges_f2sdram_address(f2s_addr),\n"
        "    .hps_bridges_f2sdram_burstcount(f2s_burst),\n"
        "    .hps_bridges_f2sdram_byteenable(f2s_be),\n"
        "    .hps_bridges_f2sdram_read(f2s_rd),\n"
        "    .hps_bridges_f2sdram_write(f2s_wr),\n"
        "    .hps_bridges_f2sdram_writedata(f2s_wdata),\n"
        "    .hps_bridges_f2sdram_readdata(f2s_rdata),\n"
        "    .hps_bridges_f2sdram_readdatavalid(f2s_rvalid),\n"
        "    .hps_bridges_f2sdram_waitrequest(f2s_waitreq),\n"
        "    .hps_bridges_lwhps_address(lw_addr),\n"
        "    .hps_bridges_lwhps_byteenable(lw_be),\n"
        "    .hps_bridges_lwhps_read(lw_rd),\n"
        "    .hps_bridges_lwhps_write(lw_wr),\n"
        "    .hps_bridges_lwhps_writedata(lw_wdata),\n"
        "    .hps_bridges_lwhps_readdata(lw_rdata),\n"
        "    .hps_bridges_lwhps_readdatavalid(lw_rvalid),\n"
        f"    .hps_bridges_lwhps_waitrequest(lw_waitreq){uart_soc_conn}\n"
        "  );\n"
        "  setun_cyclonev_hps u_hps (\n"
        "    .clk_clk(soc_sys_clk),\n"
        "    .reset_reset_n(soc_sys_rst_n),\n"
        "    .memory_mem_a(memory_mem_a),\n"
        "    .memory_mem_ba(memory_mem_ba),\n"
        "    .memory_mem_ck(memory_mem_ck),\n"
        "    .memory_mem_ck_n(memory_mem_ck_n),\n"
        "    .memory_mem_cke(memory_mem_cke),\n"
        "    .memory_mem_cs_n(memory_mem_cs_n),\n"
        "    .memory_mem_dm(memory_mem_dm),\n"
        "    .memory_mem_ras_n(memory_mem_ras_n),\n"
        "    .memory_mem_cas_n(memory_mem_cas_n),\n"
        "    .memory_mem_we_n(memory_mem_we_n),\n"
        "    .memory_mem_reset_n(memory_mem_reset_n),\n"
        "    .memory_mem_dq(memory_mem_dq),\n"
        "    .memory_mem_dqs(memory_mem_dqs),\n"
        "    .memory_mem_dqs_n(memory_mem_dqs_n),\n"
        "    .memory_mem_odt(memory_mem_odt),\n"
        "    .memory_oct_rzqin(memory_oct_rzqin),\n"
        "    .f2h_sdram0_data_address(f2s_addr),\n"
        "    .f2h_sdram0_data_burstcount(f2s_burst),\n"
        "    .f2h_sdram0_data_byteenable(f2s_be),\n"
        "    .f2h_sdram0_data_read(f2s_rd),\n"
        "    .f2h_sdram0_data_write(f2s_wr),\n"
        "    .f2h_sdram0_data_writedata(f2s_wdata),\n"
        "    .f2h_sdram0_data_readdata(f2s_rdata),\n"
        "    .f2h_sdram0_data_readdatavalid(f2s_rvalid),\n"
        "    .f2h_sdram0_data_waitrequest(f2s_waitreq),\n"
        "    .h2f_lw_avmm_address(lw_addr),\n"
        "    .h2f_lw_avmm_byteenable(lw_be),\n"
        "    .h2f_lw_avmm_read(lw_rd),\n"
        "    .h2f_lw_avmm_write(lw_wr),\n"
        "    .h2f_lw_avmm_writedata(lw_wdata),\n"
        "    .h2f_lw_avmm_readdata(lw_rdata),\n"
        "    .h2f_lw_avmm_readdatavalid(lw_rvalid),\n"
        "    .h2f_lw_avmm_waitrequest(lw_waitreq),\n"
        "    .h2f_lw_avmm_burstcount(),\n"
        "    .h2f_lw_avmm_debugaccess(),\n"
        "    .h2f_reset_reset_n()\n"
        "  );\n"
        "endmodule\n",
        "utf-8",
    )

    sdc = gw / f"{proj}.sdc"
    sdc.write_text(
        "if { [info exists ::quartus(nameofexecutable)] && "
        '![string equal "quartus_sta" $::quartus(nameofexecutable)] } {\n'
        "    create_clock -name clk50 -period 19.400 [get_ports {clk50}]\n"
        "} else {\n"
        "    create_clock -name clk50 -period 20.000 [get_ports {clk50}]\n"
        "}\n"
        "derive_pll_clocks\n"
        "derive_clock_uncertainty\n"
        "set_false_path -from [get_ports {rst_n}]\n",
        "utf-8",
    )

    dsp_qsf = (
        "set_global_assignment -name AUTO_DSP_RECOGNITION OFF\n"
        "set_global_assignment -name DSP_BLOCK_BALANCING OFF\n"
        if nodsp
        else ""
    )
    uart_qsf = (
        "set_location_assignment PIN_AG13 -to serial_tx\n"
        'set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to serial_tx\n'
        "set_location_assignment PIN_AF13 -to serial_rx\n"
        'set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to serial_rx\n'
        if with_uartbone
        else ""
    )
    (gw / f"{proj}.qpf").write_text(f'PROJECT_REVISION = "{proj}"\n', "utf-8")
    qsf = gw / f"{proj}.qsf"
    qsf.write_text(
        'set_global_assignment -name FAMILY "Cyclone V"\n'
        "set_global_assignment -name DEVICE 5CSEBA6U23I7\n"
        f"set_global_assignment -name TOP_LEVEL_ENTITY {proj}\n"
        "set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files\n"
        "set_global_assignment -name NUM_PARALLEL_PROCESSORS ALL\n"
        'set_global_assignment -name OPTIMIZATION_MODE "HIGH PERFORMANCE EFFORT"\n'
        'set_global_assignment -name FITTER_EFFORT "STANDARD FIT"\n'
        "set_global_assignment -name PHYSICAL_SYNTHESIS_COMBO_LOGIC ON\n"
        "set_global_assignment -name PHYSICAL_SYNTHESIS_REGISTER_DUPLICATION ON\n"
        "set_global_assignment -name PHYSICAL_SYNTHESIS_REGISTER_RETIMING ON\n"
        "set_global_assignment -name ROUTER_TIMING_OPTIMIZATION_LEVEL MAXIMUM\n"
        "set_global_assignment -name OPTIMIZE_MULTI_CORNER_TIMING ON\n"
        "set_global_assignment -name SYNTH_TIMING_DRIVEN_SYNTHESIS ON\n"
        "set_global_assignment -name ROUTER_CLOCKING_TOPOLOGY_ANALYSIS ON\n"
        "set_global_assignment -name PLACEMENT_EFFORT_MULTIPLIER 4.0\n"
        "set_global_assignment -name PHYSICAL_SYNTHESIS_EFFORT EXTRA\n"
        "set_global_assignment -name ADV_NETLIST_OPT_SYNTH_WYSIWYG_REMAP ON\n"
        "set_global_assignment -name ROUTER_LCELL_INSERTION_AND_LOGIC_DUPLICATION ON\n"
        "set_global_assignment -name FINAL_PLACEMENT_OPTIMIZATION ALWAYS\n"
        f"set_global_assignment -name SEED {int(seed)}\n"
        f"{dsp_qsf}"
        "set_global_assignment -name QIP_FILE "
        "setun_cyclonev_hps/synthesis/setun_cyclonev_hps.qip\n"
        f"set_global_assignment -name VERILOG_FILE {soc_verilog_name}\n"
        f"set_global_assignment -name VERILOG_FILE {proj}.v\n"
        f"set_global_assignment -name SDC_FILE {proj}.sdc\n"
        "set_location_assignment PIN_V11 -to clk50\n"
        'set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to clk50\n'
        "set_location_assignment PIN_AH17 -to rst_n\n"
        'set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to rst_n\n'
        "set_location_assignment PIN_W15 -to user_led0\n"
        'set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to user_led0\n'
        f"{uart_qsf}",
        "utf-8",
    )
    return proj


class TimingClosureError(RuntimeError):
    """Raised when strict STA timing fails to meet target frequency (WNS < 0 ns)."""


def _resolve_tool(candidates: tuple[str, ...]) -> str:
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError(f"[fpga_build] missing required executable from {candidates}.")


def _extract_critical_path(pnr_log: str) -> list[str]:
    keep: list[str] = []
    in_crit = False
    for raw in pnr_log.splitlines():
        line = raw.strip()
        if "Critical path report for clock" in line:
            in_crit = True
        if in_crit:
            keep.append(line)
            if line.startswith("Info: Max frequency for clock"):
                in_crit = False
        elif line.startswith("Info: Max frequency for clock"):
            keep.append(line)
    return keep[-80:]


def compute_ecp5_utilization_report(
    pnr_data: dict[str, object],
    target_mhz: float,
    seed: int,
    nodsp: bool,
    bitstream_sha256: str,
    critical_path_lines: list[str],
    strict_timing: bool = False,
) -> dict[str, object]:
    util = pnr_data.get("utilization", {})
    assert isinstance(util, dict)

    def _used(keys: tuple[str, ...]) -> tuple[int, int]:
        for k in keys:
            if k in util and isinstance(util[k], dict):
                return int(util[k].get("used", 0)), int(util[k].get("available", 0))
        return 0, 0

    lut4, lut4_avail = _used(("TRELLIS_COMB", "LUT4"))
    ffs, ffs_avail = _used(("TRELLIS_FF",))
    bram, bram_avail = _used(("DP16KD",))
    dsps, dsps_avail = _used(("MULT18X18D",))
    if nodsp and dsps != 0:
        raise RuntimeError(f"[fpga_build] 0-DSP invariant violated: used {dsps} MULT18X18D.")

    fmax_map = pnr_data.get("fmax", {})
    assert isinstance(fmax_map, dict) and fmax_map, "[fpga_build] empty nextpnr fmax map."
    clocks: dict[str, dict[str, float]] = {}
    sys_fmax = 0.0
    for net in sorted(fmax_map):
        entry = fmax_map[net]
        ach = float(entry["achieved"])
        con = float(entry.get("constraint", target_mhz))
        wns = round((1000.0 / con) - (1000.0 / ach), 3)
        clocks[net] = {
            "achieved_mhz": round(ach, 2),
            "constraint_mhz": round(con, 2),
            "wns_ns": wns,
        }
        if ("sys_clk" in net and "sys2x" not in net) or abs(con - target_mhz) < 1.0:
            if sys_fmax == 0.0 or "sys_clk" in net:
                sys_fmax = ach
    if sys_fmax == 0.0:
        sys_fmax = min(float(v["achieved"]) for v in fmax_map.values())

    sys_wns = round((1000.0 / target_mhz) - (1000.0 / sys_fmax), 3)
    if strict_timing and sys_wns < 0.0:
        raise TimingClosureError(
            f"[fpga_build] sys clock {sys_fmax:.2f} MHz < {target_mhz:.2f} MHz "
            f"(WNS = {sys_wns:+.3f} ns)."
        )
    return {
        "board": "ecpix5",
        "device": "LFE5UM5G-85F-8BG554C",
        "seed": int(seed),
        "nodsp": bool(nodsp),
        "lut4": lut4,
        "lut4_available": lut4_avail,
        "ffs": ffs,
        "ffs_available": ffs_avail,
        "dp16kd": bram,
        "dp16kd_available": bram_avail,
        "dsps": dsps,
        "dsps_available": dsps_avail,
        "sys_target_mhz": round(target_mhz, 2),
        "sys_fmax_mhz": round(sys_fmax, 2),
        "sys_wns_ns": sys_wns,
        "clocks": clocks,
        "bitstream_sha256": bitstream_sha256,
        "critical_path": list(critical_path_lines),
    }


def compute_de10nano_utilization_report(
    stat_data: dict[str, object],
    target_mhz: float,
    nodsp: bool,
) -> dict[str, object]:
    design = stat_data.get("design", {})
    assert isinstance(design, dict)
    cells = design.get("num_cells_by_type", {})
    assert isinstance(cells, dict)
    aluts = sum(int(v) for k, v in cells.items() if "ALUT" in k)
    ff_names = ("MISTRAL_FF", "DFF", "DFFE")
    ffs = sum(int(v) for k, v in cells.items() if k in ff_names or k.endswith("_FF"))
    m10k = sum(int(v) for k, v in cells.items() if "M10K" in k)
    dsps = sum(int(v) for k, v in cells.items() if "DSP" in k or "MUL" in k)
    if nodsp and dsps != 0:
        raise RuntimeError(f"[fpga_build] Cyclone V 0-DSP invariant violated: {dsps} DSPs.")
    return {
        "board": "de10nano",
        "device": "5CSEBA6U23I7",
        "nodsp": bool(nodsp),
        "aluts": aluts,
        "ffs": ffs,
        "m10k": m10k,
        "dsps": dsps,
        "sys_target_mhz": round(target_mhz, 2),
    }


def compute_de10nano_quartus_report(
    fit_summary: str,
    sta_rpt: str,
    *,
    target_mhz: float,
    seed: int,
    nodsp: bool,
    sof_sha256: str,
    rbf_sha256: str,
    strict_timing: bool = False,
) -> dict[str, object]:
    """Parse Quartus Fitter summary + TimeQuest STA report and enforce 0-DSP & WNS gates."""

    def _first_int(pattern: str) -> int:
        m = re.search(pattern, fit_summary, re.IGNORECASE)
        return int(m.group(1).replace(",", "")) if m else 0

    alms = _first_int(r"Logic utilization \(in ALMs\)\s*:\s*([0-9,]+)")
    ffs = _first_int(r"Total registers\s*:\s*([0-9,]+)")
    m10k = _first_int(r"Total RAM Blocks\s*:\s*([0-9,]+)")
    dsps = _first_int(r"Total DSP Blocks\s*:\s*([0-9,]+)")
    if nodsp and dsps != 0:
        raise RuntimeError(f"[fpga_build] Quartus Cyclone V 0-DSP invariant violated: {dsps} DSPs.")

    row_pat = re.compile(
        r";\s*([0-9]+(?:\.[0-9]+)?)\s*MHz\s*;\s*"
        r"([0-9]+(?:\.[0-9]+)?)\s*MHz\s*;\s*([^;\n]+?)\s*;"
    )
    fmax_rows = [
        (min(float(m.group(1)), float(m.group(2))), m.group(3)) for m in row_pat.finditer(sta_rpt)
    ]
    if not fmax_rows:
        raise RuntimeError("[fpga_build] Could not parse Fmax from Quartus .sta.rpt.")
    sys_rows = [
        f for f, clk in fmax_rows if any(k in clk for k in ("divclk", "crg_pll", "sys_clk"))
    ]
    sys_fmax = min(sys_rows) if sys_rows else min(f for f, _ in fmax_rows)

    setup_vals: list[float] = []
    for sec in re.finditer(r";[^\n]*Setup Summary[^\n]*;\n(?:\+[-+]+\+\n|;[^\n]*\n)+", sta_rpt):
        for r in re.finditer(
            r";\s*([^;\n]+?)\s*;\s*(-?[0-9]+(?:\.[0-9]+)?)\s*;\s*"
            r"(-?[0-9]+(?:\.[0-9]+)?)\s*;",
            sec.group(0),
        ):
            if any(k in r.group(1) for k in ("divclk", "crg_pll", "sys_clk", "cd_sys")):
                setup_vals.append(float(r.group(2)))
    slack_matches = [
        float(m.group(1)) for m in re.finditer(r"Slack\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)", sta_rpt)
    ]
    if setup_vals:
        sys_wns = min(setup_vals)
    elif slack_matches:
        sys_wns = min(slack_matches)
    else:
        sys_wns = round((1000.0 / target_mhz) - (1000.0 / sys_fmax), 3)
    if strict_timing and sys_wns < 0.0:
        raise TimingClosureError(
            f"[fpga_build] DE10-Nano STA failed: {sys_fmax:.2f} MHz < {target_mhz:.2f} MHz "
            f"(WNS = {sys_wns:+.3f} ns)."
        )
    return {
        "board": "de10nano",
        "device": "5CSEBA6U23I7",
        "toolchain": "quartus",
        "seed": int(seed),
        "nodsp": bool(nodsp),
        "alms": alms,
        "ffs": ffs,
        "m10k": m10k,
        "dsps": dsps,
        "sys_target_mhz": round(target_mhz, 2),
        "sys_fmax_mhz": round(sys_fmax, 2),
        "sys_wns_ns": round(sys_wns, 3),
        "sof_sha256": sof_sha256,
        "rbf_sha256": rbf_sha256,
    }


def build_board(
    board: str = "ecpix5",
    output_dir: Path | str | None = None,
    rows: int = 4,
    lanes: int = 64,
    group_size: int = 128,
    max_k: int = 4096,
    max_rows: int = 4096,
    sys_clk_freq: int = int(100e6),
    seed: int = 1,
    nodsp: bool = True,
    strict_timing: bool = False,
    with_etherbone: bool = False,
    with_uartbone: bool = False,
    toolchain: str = "yosys",
    archive: bool = False,
) -> dict[str, object]:
    if toolchain not in ("yosys", "quartus", "auto"):
        raise ValueError(f"[fpga_build] unsupported toolchain {toolchain!r}.")
    out = Path(output_dir or f"build/fpga/{board}")
    out.mkdir(parents=True, exist_ok=True)
    nodsp_flag = " -nodsp" if nodsp else ""
    target_mhz = sys_clk_freq / 1e6

    eff_toolchain = toolchain
    if board == "de10nano" and toolchain == "auto":
        eff_toolchain = "quartus" if shutil.which("quartus_map") else "yosys"

    sof_path: Path | None = None
    rbf_path: Path | None = None

    if board == "ecpix5":
        yosys_bin = _resolve_tool(("yosys",))
        soc = SetunECPIX5SoC(
            sys_clk_freq=sys_clk_freq,
            accel_rows=rows,
            accel_lanes=lanes,
            accel_group_size=group_size,
            accel_max_k=max_k,
            accel_max_rows=max_rows,
            with_etherbone=with_etherbone,
        )
        Builder(
            soc,
            output_dir=str(out),
            csr_json=str(out / "csr.json"),
            compile_software=False,
            compile_gateware=False,
        ).build(run=False)
        gw = out / "gateware"
        v_file = next(p for p in sorted(gw.glob("*.v")) if p.name != "cyclonev_yosys_bb.v")
        top = v_file.stem
        subprocess.run(
            [
                yosys_bin,
                "-ql",
                "synth.log",
                "-p",
                f"read_verilog {v_file.name}; synth_ecp5 -top {top}{nodsp_flag} -json {top}.json",
            ],
            cwd=gw,
            check=True,
        )
        nextpnr_bin = _resolve_tool(("nextpnr-ecp5", "yowasp-nextpnr-ecp5"))
        pnr_cmd = [
            nextpnr_bin,
            "--um5g-85k",
            "--package",
            "CABGA554",
            "--speed",
            "8",
            "--seed",
            str(seed),
            "--freq",
            f"{target_mhz:.2f}",
            "--json",
            f"{top}.json",
            "--lpf",
            f"{top}.lpf",
            "--textcfg",
            f"{top}.config",
            "--report",
            "pnr_report.json",
        ]
        if not strict_timing:
            pnr_cmd.append("--timing-allow-fail")
        pnr_proc = subprocess.run(pnr_cmd, cwd=gw, capture_output=True, text=True)
        pnr_log = (pnr_proc.stdout or "") + "\n" + (pnr_proc.stderr or "")
        (gw / "pnr.log").write_text(pnr_log, "utf-8")
        if pnr_proc.returncode != 0:
            raise RuntimeError("\n".join(pnr_log.splitlines()[-25:]))

        ecppack_bin = _resolve_tool(("ecppack", "yowasp-ecppack"))
        bit_path = gw / f"{top}.bit"
        subprocess.run(
            [ecppack_bin, "--compress", f"{top}.config", "--bit", bit_path.name],
            cwd=gw,
            check=True,
        )
        sha = hashlib.sha256(bit_path.read_bytes()).hexdigest()
        pnr_data = json.loads((gw / "pnr_report.json").read_text("utf-8"))
        report = compute_ecp5_utilization_report(
            pnr_data=pnr_data,
            target_mhz=target_mhz,
            seed=seed,
            nodsp=nodsp,
            bitstream_sha256=sha,
            critical_path_lines=_extract_critical_path(pnr_log),
            strict_timing=strict_timing,
        )
    elif board == "de10nano" and eff_toolchain == "yosys":
        yosys_bin = _resolve_tool(("yosys",))
        soc = SetunDE10NanoSoC(
            sys_clk_freq=sys_clk_freq,
            accel_rows=rows,
            accel_lanes=lanes,
            accel_group_size=group_size,
            accel_max_k=max_k,
            accel_max_rows=max_rows,
            with_uartbone=with_uartbone,
        )
        Builder(
            soc,
            output_dir=str(out),
            csr_json=str(out / "csr.json"),
            compile_software=False,
            compile_gateware=False,
        ).build(run=False)
        gw = out / "gateware"
        v_file = next(p for p in sorted(gw.glob("*.v")) if p.name != "cyclonev_yosys_bb.v")
        top = v_file.stem
        subprocess.run(
            [
                yosys_bin,
                "-ql",
                "synth.log",
                "-p",
                f"read_verilog {_write_cyclonev_yosys_shims(gw, soc).name} {v_file.name}; "
                f"hierarchy -top {top}; "
                "setattr -set keep 1 t:setun_cyclonev_hps t:ALTPLL "
                "t:cyclonev_hps_interface_fpga2sdram; "
                f"synth_intel_alm -family cyclonev{nodsp_flag} -top {top}; "
                "tee -q -o stat.json stat -json",
            ],
            cwd=gw,
            check=True,
        )
        stat_data = json.loads((gw / "stat.json").read_text("utf-8"))
        report = compute_de10nano_utilization_report(
            stat_data=stat_data,
            target_mhz=target_mhz,
            nodsp=nodsp,
        )
    elif board == "de10nano" and eff_toolchain == "quartus":
        qsys_script_bin = _resolve_tool(("qsys-script",))
        qsys_gen_bin = _resolve_tool(("qsys-generate",))
        q_map_bin = _resolve_tool(("quartus_map",))
        q_fit_bin = _resolve_tool(("quartus_fit",))
        q_asm_bin = _resolve_tool(("quartus_asm",))
        q_sta_bin = _resolve_tool(("quartus_sta",))
        q_cpf_bin = _resolve_tool(("quartus_cpf",))

        soc = SetunDE10NanoSoC(
            sys_clk_freq=sys_clk_freq,
            accel_rows=rows,
            accel_lanes=lanes,
            accel_group_size=group_size,
            accel_max_k=max_k,
            accel_max_rows=max_rows,
            with_uartbone=with_uartbone,
            expose_hps_ios=True,
        )
        Builder(
            soc,
            output_dir=str(out),
            csr_json=str(out / "csr.json"),
            compile_software=False,
            compile_gateware=False,
        ).build(run=False)
        gw = out / "gateware"
        excluded_v = {"cyclonev_yosys_bb.v", "setun_de10nano.v"}
        v_file = next(p for p in sorted(gw.glob("*.v")) if p.name not in excluded_v)
        proj = _write_de10nano_quartus_collateral(
            gw,
            soc_top=v_file.stem,
            soc_verilog_name=v_file.name,
            target_mhz=target_mhz,
            seed=seed,
            nodsp=nodsp,
            with_uartbone=with_uartbone,
        )

        q_log = gw.parent / "quartus_build.log"
        q_log.write_text("", "utf-8")
        print(f"[fpga_build] Logging Qsys/Quartus output to {q_log}", file=sys.stderr, flush=True)

        def _run_q(cmd: list[str]) -> None:
            step = Path(cmd[0]).name
            t0 = time.monotonic()
            print(f"[fpga_build] Running {step} ...", end=" ", file=sys.stderr, flush=True)
            with q_log.open("a", encoding="utf-8") as lf:
                lf.write(f"\n=== {' '.join(cmd)} ===\n")
                lf.flush()
                try:
                    subprocess.run(cmd, cwd=gw, check=True, stdout=lf, stderr=subprocess.STDOUT)
                except subprocess.CalledProcessError:
                    print("FAILED", file=sys.stderr, flush=True)
                    tail = q_log.read_text("utf-8", errors="ignore").splitlines()[-40:]
                    print("\n".join(tail), file=sys.stderr, flush=True)
                    raise
            print(f"done ({time.monotonic() - t0:.1f}s)", file=sys.stderr, flush=True)

        _run_q([qsys_script_bin, f"--quartus-project={proj}", "--script=create_setun_hps.tcl"])
        _run_q([qsys_gen_bin, "setun_cyclonev_hps.qsys", "--synthesis=VERILOG"])
        _run_q([q_map_bin, proj])

        submod_dir = gw / "setun_cyclonev_hps" / "synthesis" / "submodules"
        if submod_dir.exists():
            for pin_tcl in sorted(submod_dir.glob("*pin_assignments.tcl")):
                _run_q([q_sta_bin, "-t", str(pin_tcl.relative_to(gw)), proj])

        _run_q([q_fit_bin, proj])
        _run_q([q_asm_bin, proj])
        _run_q([q_sta_bin, proj])

        out_files = gw / "output_files"
        sof_path = out_files / f"{proj}.sof"
        rbf_path = out_files / f"{proj}.rbf"
        _run_q(
            [
                q_cpf_bin,
                "-c",
                "-o",
                "bitstream_compression=on",
                str(sof_path.relative_to(gw)),
                str(rbf_path.relative_to(gw)),
            ]
        )
        sof_sha = hashlib.sha256(sof_path.read_bytes()).hexdigest()
        rbf_sha = hashlib.sha256(rbf_path.read_bytes()).hexdigest()
        fit_summary = (out_files / f"{proj}.fit.summary").read_text("utf-8")
        sta_rpt = (out_files / f"{proj}.sta.rpt").read_text("utf-8")
        report = compute_de10nano_quartus_report(
            fit_summary=fit_summary,
            sta_rpt=sta_rpt,
            target_mhz=target_mhz,
            seed=seed,
            nodsp=nodsp,
            sof_sha256=sof_sha,
            rbf_sha256=rbf_sha,
            strict_timing=strict_timing,
        )
    else:
        raise ValueError(f"[fpga_build] unsupported board {board!r}.")

    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    (out / "utilization.json").write_text(payload, "utf-8")
    if archive:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / f"fpga_{board}.json").write_text(payload, "utf-8")
        arch = ARCHIVE_ROOT / board
        arch.mkdir(parents=True, exist_ok=True)
        (arch / "utilization.json").write_text(payload, "utf-8")
        if board == "ecpix5":
            shutil.copy2(bit_path, arch / bit_path.name)
            shutil.copy2(gw / "pnr_report.json", arch / "pnr_report.json")
        elif sof_path is not None and rbf_path is not None:
            shutil.copy2(sof_path, arch / sof_path.name)
            shutil.copy2(rbf_path, arch / rbf_path.name)
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Setun Reproducible FPGA Build (Tasks 6.2, 6.3 & 7.3d)")
    p.add_argument("--board", choices=("ecpix5", "de10nano"), default="ecpix5")
    p.add_argument("--toolchain", choices=("yosys", "quartus", "auto"), default="yosys")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--lanes", type=int, default=64)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--max-k", type=int, default=4096)
    p.add_argument("--max-rows", type=int, default=4096)
    p.add_argument("--sys-clk-freq", type=int, default=int(100e6))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--use-dsp", action="store_true")
    p.add_argument("--strict-timing", action="store_true")
    p.add_argument("--with-etherbone", action="store_true")
    p.add_argument("--with-uartbone", action="store_true")
    p.add_argument("--archive", action="store_true")
    args = p.parse_args(argv)
    rep = build_board(
        board=args.board,
        output_dir=args.output_dir,
        rows=args.rows,
        lanes=args.lanes,
        group_size=args.group_size,
        max_k=args.max_k,
        max_rows=args.max_rows,
        sys_clk_freq=args.sys_clk_freq,
        seed=args.seed,
        nodsp=not args.use_dsp,
        strict_timing=args.strict_timing,
        with_etherbone=args.with_etherbone,
        with_uartbone=args.with_uartbone,
        toolchain=args.toolchain,
        archive=args.archive,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "critical_path"}, indent=2))


if __name__ == "__main__":
    main()
