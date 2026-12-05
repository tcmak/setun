"""TDD unit tests for reproducible FPGA builds and STA slack checks (Tasks 6.2 & 6.3)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from litex.soc.integration.builder import Builder

from scripts.fpga_build import (
    TimingClosureError,
    build_board,
    compute_de10nano_utilization_report,
    compute_ecp5_utilization_report,
)
from targets.de10nano import SetunDE10NanoSoC
from targets.ecpix5 import SetunECPIX5SoC


def test_ecpix5_and_de10nano_gateware_emit_and_csr_parity(tmp_path: Path) -> None:
    for name, cls in (("ecpix5", SetunECPIX5SoC), ("de10nano", SetunDE10NanoSoC)):
        out = tmp_path / name
        soc = cls(accel_rows=2, accel_lanes=16, accel_group_size=32, accel_max_k=128)
        assert soc.mem_map["main_ram"] == 0x40000000
        csr_path = out / "csr.json"
        Builder(
            soc,
            output_dir=str(out),
            csr_json=str(csr_path),
            compile_software=False,
            compile_gateware=False,
        ).build(run=False)
        gw = out / "gateware"
        assert any(gw.glob("*.v"))
        regs = json.loads(csr_path.read_text("utf-8"))["csr_registers"]
        for req in ("ternary_accel_ctrl", "ternary_accel_status", "ternary_accel_weight_addr"):
            assert req in regs


def test_ecp5_report_determinism_and_strict_wns() -> None:
    fake_pnr = {
        "utilization": {
            "TRELLIS_COMB": {"used": 41200, "available": 83640},
            "TRELLIS_FF": {"used": 8500, "available": 83640},
            "DP16KD": {"used": 24, "available": 208},
            "MULT18X18D": {"used": 0, "available": 156},
        },
        "fmax": {
            "$glbnet$main_crg_sys_clk": {"achieved": 112.5, "constraint": 100.0},
            "$glbnet$main_crg_sys2x_clk": {"achieved": 225.0, "constraint": 200.0},
        },
    }
    r1 = compute_ecp5_utilization_report(
        pnr_data=fake_pnr,
        target_mhz=100.0,
        seed=1,
        nodsp=True,
        bitstream_sha256="ab" * 32,
        critical_path_lines=["Max frequency for clock 'sys': 112.50 MHz"],
        strict_timing=True,
    )
    r2 = compute_ecp5_utilization_report(
        pnr_data=fake_pnr,
        target_mhz=100.0,
        seed=1,
        nodsp=True,
        bitstream_sha256="ab" * 32,
        critical_path_lines=["Max frequency for clock 'sys': 112.50 MHz"],
        strict_timing=True,
    )
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert r1["sys_fmax_mhz"] == pytest.approx(112.5)
    assert r1["sys_wns_ns"] == pytest.approx(10.0 - (1000.0 / 112.5), rel=1e-3)
    assert r1["dsps"] == 0

    slow_pnr = {
        **fake_pnr,
        "fmax": {"$glbnet$main_crg_sys_clk": {"achieved": 82.0, "constraint": 100.0}},
    }
    with pytest.raises(TimingClosureError):
        compute_ecp5_utilization_report(
            pnr_data=slow_pnr,
            target_mhz=100.0,
            seed=1,
            nodsp=True,
            bitstream_sha256="cd" * 32,
            critical_path_lines=[],
            strict_timing=True,
        )


def test_de10nano_report_determinism_and_zero_dsp() -> None:
    stat = {
        "design": {
            "num_cells_by_type": {
                "MISTRAL_ALUT4": 12400,
                "MISTRAL_ALUT5": 3100,
                "MISTRAL_FF": 6200,
                "MISTRAL_M10K": 18,
            }
        }
    }
    r1 = compute_de10nano_utilization_report(stat, target_mhz=100.0, nodsp=True)
    r2 = compute_de10nano_utilization_report(stat, target_mhz=100.0, nodsp=True)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert r1["aluts"] == 15500
    assert r1["m10k"] == 18
    assert r1["dsps"] == 0


@pytest.mark.skipif(
    os.environ.get("SETUN_NIGHTLY") != "1", reason="Full Yosys SoC synth in nightly"
)
def test_build_board_de10nano_reproducible_utilization(tmp_path: Path) -> None:
    r1 = build_board(
        "de10nano", tmp_path / "r1", rows=1, lanes=16, group_size=16, max_k=32, max_rows=16
    )
    r2 = build_board(
        "de10nano", tmp_path / "r2", rows=1, lanes=16, group_size=16, max_k=32, max_rows=16
    )
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert r1["aluts"] > 0 and r1["dsps"] == 0


def test_fpga_build_mocked_flows_guards_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fast mocked unit tests covering build_board (ECP5 + CycloneV), guards, and CLI main()."""
    import scripts.fpga_build as fb

    # 1. _resolve_tool missing binary & _extract_critical_path branches
    monkeypatch.setattr(fb.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="missing required executable"):
        fb._resolve_tool(("nonexistent_tool_xyz",))
    monkeypatch.undo()

    sample_log = "\n".join(
        [
            "Info: routing...",
            "Info: Critical path report for clock '$glbnet$sys_clk':",
            "Info:   logic 0.14 ns",
            "Info: Max frequency for clock '$glbnet$sys_clk': 101.42 MHz (PASS at 100.00 MHz)",
            "Info: Max frequency for clock '$glbnet$init_clk': 379.08 MHz (PASS at 25.00 MHz)",
        ]
    )
    crit = fb._extract_critical_path(sample_log)
    assert len(crit) == 4 and "101.42 MHz" in crit[2] and "379.08 MHz" in crit[3]

    # 2. 0-DSP violation guards & fallback clock selection in utilization helpers
    with pytest.raises(RuntimeError, match="0-DSP invariant violated"):
        compute_ecp5_utilization_report(
            pnr_data={
                "utilization": {"MULT18X18D": {"used": 2, "available": 156}},
                "fmax": {"sys_clk": {"achieved": 105.0, "constraint": 100.0}},
            },
            target_mhz=100.0,
            seed=1,
            nodsp=True,
            bitstream_sha256="00" * 32,
            critical_path_lines=[],
        )
    fallback_rep = compute_ecp5_utilization_report(
        pnr_data={
            "utilization": {},
            "fmax": {"other_clk": {"achieved": 110.0, "constraint": 50.0}},
        },
        target_mhz=100.0,
        seed=1,
        nodsp=True,
        bitstream_sha256="11" * 32,
        critical_path_lines=[],
    )
    assert fallback_rep["lut4"] == 0 and fallback_rep["sys_fmax_mhz"] == 110.0

    with pytest.raises(RuntimeError, match="Cyclone V 0-DSP invariant violated"):
        compute_de10nano_utilization_report(
            {"design": {"num_cells_by_type": {"MISTRAL_DSP": 1}}}, target_mhz=100.0, nodsp=True
        )

    # 3. Mocked ecpix5 (with_etherbone=True, archive=True) & de10nano builds + main(argv)
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir()
    arch_dir = tmp_path / "archive"
    monkeypatch.setattr(fb, "REPORTS_DIR", rep_dir)
    monkeypatch.setattr(fb, "ARCHIVE_ROOT", arch_dir)
    monkeypatch.setattr(fb.shutil, "which", lambda name: f"/usr/bin/{name}")

    pnr_rc = 0

    def _fake_run(cmd: list[str], **kwargs: object):
        cwd = Path(str(kwargs["cwd"]))
        exe = Path(cmd[0]).name
        if "yosys" in exe:
            if "stat.json" in " ".join(cmd):
                (cwd / "stat.json").write_text(
                    json.dumps(
                        {
                            "design": {
                                "num_cells_by_type": {
                                    "MISTRAL_ALUT4": 500,
                                    "MISTRAL_FF": 200,
                                    "MISTRAL_M10K": 8,
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "nextpnr" in exe:
            (cwd / "pnr_report.json").write_text(
                json.dumps(
                    {
                        "utilization": {
                            "TRELLIS_COMB": {"used": 1200, "available": 83640},
                            "TRELLIS_FF": {"used": 600, "available": 83640},
                            "DP16KD": {"used": 10, "available": 208},
                            "MULT18X18D": {"used": 0, "available": 156},
                        },
                        "fmax": {"$glbnet$sys_clk": {"achieved": 102.5, "constraint": 100.0}},
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, pnr_rc, sample_log, "")
        if "ecppack" in exe:
            bit_name = cmd[cmd.index("--bit") + 1]
            (cwd / bit_name).write_bytes(b"FAKEBITSTREAM")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return real_run(cmd, **kwargs)

    import subprocess

    real_run = subprocess.run
    monkeypatch.setattr(fb.subprocess, "run", _fake_run)

    fb.main(
        [
            "--board",
            "ecpix5",
            "--output-dir",
            str(tmp_path / "ecp_out"),
            "--rows",
            "1",
            "--lanes",
            "16",
            "--group-size",
            "16",
            "--with-etherbone",
            "--archive",
        ]
    )
    assert "102.5" in capsys.readouterr().out
    assert (rep_dir / "fpga_ecpix5.json").exists()
    assert (arch_dir / "ecpix5" / "pnr_report.json").exists()

    rep_de10 = build_board(
        board="de10nano",
        output_dir=tmp_path / "de10_out",
        rows=1,
        lanes=16,
        group_size=16,
        max_k=32,
        max_rows=16,
        archive=True,
    )
    assert rep_de10["m10k"] == 8 and (rep_dir / "fpga_de10nano.json").exists()

    with pytest.raises(ValueError, match="unsupported board"):
        build_board(board="invalid_board", output_dir=tmp_path / "bad")

    pnr_rc = 2
    with pytest.raises(RuntimeError):
        build_board(
            board="ecpix5",
            output_dir=tmp_path / "ecp_fail",
            rows=1,
            lanes=16,
            group_size=16,
            max_k=32,
            max_rows=16,
        )


def test_de10nano_soc_bridge_modes_and_ddr_window(tmp_path: Path) -> None:
    """Verify SetunDE10NanoSoC 0x2000_0000 offset, lwhps2fpga, uartbone & conduit modes."""
    with pytest.raises(ValueError, match="At least one host CSR bridge"):
        SetunDE10NanoSoC(with_lwhps2fpga=False, with_uartbone=False)

    soc_uart = SetunDE10NanoSoC(
        accel_rows=1,
        accel_lanes=16,
        accel_group_size=16,
        accel_max_k=32,
        with_lwhps2fpga=False,
        with_uartbone=True,
    )
    assert soc_uart.hps_ddr.base_word_offset == 0x0800_0000
    assert soc_uart.hps_ddr.window_words == 0x0800_0000

    soc_conduit = SetunDE10NanoSoC(
        accel_rows=1,
        accel_lanes=16,
        accel_group_size=16,
        accel_max_k=32,
        with_lwhps2fpga=True,
        with_uartbone=True,
        expose_hps_ios=True,
    )
    out = tmp_path / "de10_conduit"
    Builder(
        soc_conduit,
        output_dir=str(out),
        csr_json=str(out / "csr.json"),
        compile_software=False,
        compile_gateware=False,
    ).build(run=False)
    v_txt = next((out / "gateware").glob("*.v")).read_text("utf-8")
    assert "hps_bridges_f2sdram_address" in v_txt
    assert "hps_bridges_lwhps_address" in v_txt
