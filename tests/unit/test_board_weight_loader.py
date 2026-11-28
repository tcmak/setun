"""TDD tests for Season 3 Task 3.3b (--backend board) and Task 6.4 (.ttape DDR weight loader)."""

from __future__ import annotations

import socket
import struct
import threading
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
from litex.tools.remote.etherbone import (
    EtherboneIPC,
    EtherbonePacket,
    EtherboneRecord,
    EtherboneWrites,
)

from setun.cli import main as cli_main
from setun.ref.m0 import load_m0_model
from setun.runtime.driver import (
    RefBusBackend,
    StdlibEtherboneClient,
    StdlibUARTBoneClient,
    _create_board_client,
    _decode_eb_reply,
    _run_immediate,
    _uartbone_max_write_words,
    open_backend,
)
from setun.runtime.m0_runner import run_m0_greedy
from setun.runtime.weight_loader import (
    WeightLoaderChecksumError,
    build_m0_ddr_arena,
    export_ttape_sd_image,
    load_ttape_to_ddr,
    stage_m0_model_to_ddr,
    verify_ttape_container,
    verify_ttape_sd_image,
)

M0_TTAPE = Path("models/m0_toy.ttape")


def _new_m0_ref_bus() -> RefBusBackend:
    m = load_m0_model(M0_TTAPE)
    return RefBusBackend(
        rows=4,
        lanes=m.config.lanes,
        group_size=m.config.group_size,
        beat_bits=max(64, 2 * m.config.lanes),
        max_k=512,
        max_rows=512,
    )


@contextmanager
def _litex_udp_etherbone_mock(bus: RefBusBackend):
    """Real LiteX EtherbonePacket UDP responder backed by RefBusBackend."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(0.05)
    port = sock.getsockname()[1]
    stop = threading.Event()

    def _serve() -> None:
        while not stop.is_set():
            try:
                raw, peer = sock.recvfrom(8192)
            except TimeoutError:
                continue
            except OSError:
                break
            pkt = EtherbonePacket(addr_width=32, init=raw)
            pkt.decode()
            if pkt.pf:
                resp = EtherbonePacket(addr_width=32)
                resp.pr = 1
                resp.encode()
                sock.sendto(bytes(resp.bytes), peer)
                continue
            for rec in pkt.records:
                if rec.wcount and rec.writes is not None:
                    _run_immediate(bus.write_words(rec.writes.base_addr, rec.writes.get_datas()))
                if rec.rcount and rec.reads is not None:
                    vals = [_run_immediate(bus.read32(a)) for a in rec.reads.get_addrs()]
                    reply_rec = EtherboneRecord(addr_size=4)
                    reply_rec.writes = EtherboneWrites(
                        addr_size=4, base_addr=rec.reads.base_ret_addr, datas=vals
                    )
                    reply_rec.wcount = len(vals)
                    reply_pkt = EtherbonePacket(addr_width=32)
                    reply_pkt.records = [reply_rec]
                    reply_pkt.encode()
                    sock.sendto(bytes(reply_pkt.bytes), peer)

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    try:
        yield f"udp://127.0.0.1:{port}"
    finally:
        stop.set()
        sock.close()
        th.join(timeout=2.0)


@contextmanager
def _litex_tcp_etherbone_mock(bus: RefBusBackend):
    """Real LiteX EtherboneIPC TCP responder backed by RefBusBackend."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(0.05)
    port = srv.getsockname()[1]
    stop = threading.Event()
    ipc = EtherboneIPC()

    def _serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            conn.settimeout(0.05)
            with conn:
                while not stop.is_set():
                    hdr = bytearray()
                    eof = False
                    while len(hdr) < 12 and not stop.is_set():
                        try:
                            c = conn.recv(12 - len(hdr))
                        except TimeoutError:
                            continue
                        if not c:
                            eof = True
                            break
                        hdr.extend(c)
                    if eof or len(hdr) < 12:
                        break
                    wc, rc = hdr[10], hdr[11]
                    rem = (4 * wc + 4 if wc else 0) + (4 * (rc + 1) if rc else 0)
                    body = bytearray()
                    while len(body) < rem and not stop.is_set():
                        try:
                            c = conn.recv(rem - len(body))
                        except TimeoutError:
                            continue
                        if not c:
                            eof = True
                            break
                        body.extend(c)
                    if eof or len(body) < rem:
                        break
                    raw = bytes(hdr + body)
                    pkt = EtherbonePacket(addr_width=32, init=raw)
                    pkt.decode()
                    for rec in pkt.records:
                        if rec.wcount and rec.writes is not None:
                            _run_immediate(
                                bus.write_words(rec.writes.base_addr, rec.writes.get_datas())
                            )
                        if rec.rcount and rec.reads is not None:
                            vals = [_run_immediate(bus.read32(a)) for a in rec.reads.get_addrs()]
                            reply_rec = EtherboneRecord(addr_size=4)
                            reply_rec.writes = EtherboneWrites(
                                addr_size=4, base_addr=rec.reads.base_ret_addr, datas=vals
                            )
                            reply_rec.wcount = len(vals)
                            reply_pkt = EtherbonePacket(addr_width=32)
                            reply_pkt.records = [reply_rec]
                            reply_pkt.encode()
                            ipc.send_packet(conn, reply_pkt)

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    try:
        yield f"eb-tcp://127.0.0.1:{port}"
    finally:
        stop.set()
        srv.close()
        th.join(timeout=2.0)


@contextmanager
def _uartbone_tcp_mock(bus: RefBusBackend):
    """UARTBone TCP responder backed by RefBusBackend."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(0.05)
    port = srv.getsockname()[1]
    stop = threading.Event()

    def _recv_exact(conn: socket.socket, n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n and not stop.is_set():
            try:
                c = conn.recv(n - len(buf))
            except TimeoutError:
                continue
            if not c:
                return None
            buf.extend(c)
        return bytes(buf) if len(buf) == n else None

    def _serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            conn.settimeout(0.05)
            with conn:
                while not stop.is_set():
                    hdr = _recv_exact(conn, 6)
                    if hdr is None:
                        break
                    cmd, count, word_addr = struct.unpack(">BBI", hdr)
                    byte_addr = word_addr * 4
                    if cmd == 0x01:
                        body = _recv_exact(conn, 4 * count)
                        if body is None:
                            break
                        words = struct.unpack(f">{count}I", body)
                        _run_immediate(bus.write_words(byte_addr, words))
                    elif cmd == 0x02:
                        words = _run_immediate(bus.read_words(byte_addr, count))
                        conn.sendall(struct.pack(f">{count}I", *words))

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    try:
        yield f"uart-tcp://127.0.0.1:{port}"
    finally:
        stop.set()
        srv.close()
        th.join(timeout=2.0)


@pytest.mark.parametrize("scheme", ["udp", "eb-tcp", "uart-tcp"])
def test_board_transports_load_weights_and_16_token_parity(
    scheme: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify --backend board over UDP Etherbone, TCP Etherbone, and UARTBone matches ref."""
    model = load_m0_model(M0_TTAPE)
    ref_toks, _, _, _ = run_m0_greedy(model, backend="ref", prompt_tokens=(1,), max_new_tokens=16)

    bus = _new_m0_ref_bus()
    ctx = (
        _litex_udp_etherbone_mock(bus)
        if scheme == "udp"
        else (_litex_tcp_etherbone_mock(bus) if scheme == "eb-tcp" else _uartbone_tcp_mock(bus))
    )
    with ctx as uri:
        rc_lw = cli_main(["load-weights", str(M0_TTAPE), "--backend", "board", "--board-uri", uri])
        assert rc_lw == 0
        err_lw = capsys.readouterr().err
        assert "verified=True" in err_lw and "write_MB/s=" in err_lw

        rc_run = cli_main(
            ["run", str(M0_TTAPE), "--backend", "board", "--board-uri", uri, "--tokens", "16"]
        )
        assert rc_run == 0
        captured = capsys.readouterr()
        got_toks = [int(x) for x in captured.out.strip().split()]
        assert got_toks == ref_toks
        assert "backend=board" in captured.err


def test_weight_loader_fnv1a_corruptions_and_sd_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify header/section/DDR/SD FNV-1a corruption checks and DDR mismatch localization."""
    raw_ok = M0_TTAPE.read_bytes()
    crc = verify_ttape_container(M0_TTAPE)
    assert crc.file_bytes == len(raw_ok) and len(crc.section_fnv1a_32) >= 4

    # 1. Truncated, bad magic, bad version, bad reserved, bad header CRC, bad len, bad section CRC
    short_p = tmp_path / "short.ttape"
    short_p.write_bytes(b"TTAP")
    with pytest.raises(WeightLoaderChecksumError, match="truncated header"):
        verify_ttape_container(short_p)

    bad_magic = tmp_path / "magic.ttape"
    bad_magic.write_bytes(b"XXXX" + raw_ok[4:])
    with pytest.raises(WeightLoaderChecksumError, match="expected TTAP magic"):
        verify_ttape_container(bad_magic)

    bad_ver = bytearray(raw_ok)
    bad_ver[4] = 9
    (tmp_path / "ver.ttape").write_bytes(bad_ver)
    with pytest.raises(WeightLoaderChecksumError, match="unsupported version"):
        verify_ttape_container(tmp_path / "ver.ttape")

    bad_res = bytearray(raw_ok)
    bad_res[25] = 1
    (tmp_path / "res.ttape").write_bytes(bad_res)
    with pytest.raises(WeightLoaderChecksumError, match="invalid header flags/reserved"):
        verify_ttape_container(tmp_path / "res.ttape")

    bad_hdr = bytearray(raw_ok)
    bad_hdr[12] ^= 0x01
    (tmp_path / "hdr.ttape").write_bytes(bad_hdr)
    with pytest.raises(WeightLoaderChecksumError, match="header FNV-1a-32 mismatch"):
        verify_ttape_container(tmp_path / "hdr.ttape")

    # Append 1 byte -> length mismatch while keeping header CRC recalculated
    from setun.ref.format import _header_fnv1a_32

    bad_len = bytearray(raw_ok + b"\x00")
    struct.pack_into("<I", bad_len, 12, _header_fnv1a_32(bytes(bad_len[:32])))
    (tmp_path / "len.ttape").write_bytes(bad_len)
    with pytest.raises(WeightLoaderChecksumError, match="payload length mismatch"):
        verify_ttape_container(tmp_path / "len.ttape")

    # Corrupt artifact_id only
    bad_art = bytearray(raw_ok)
    bad_art[16] ^= 0xFF
    struct.pack_into("<I", bad_art, 12, _header_fnv1a_32(bytes(bad_art[:32])))
    (tmp_path / "art.ttape").write_bytes(bad_art)
    with pytest.raises(WeightLoaderChecksumError, match="artifact_id FNV-1a-64 mismatch"):
        verify_ttape_container(tmp_path / "art.ttape")

    # Corrupt payload byte with valid artifact_id + header CRC -> section payload FNV-1a mismatch
    from setun.ref.format import _fnv1a_64

    bad_pay = bytearray(raw_ok)
    bad_pay[-1] ^= 0x55
    struct.pack_into("<Q", bad_pay, 16, _fnv1a_64(bytes(bad_pay[32:])))
    struct.pack_into("<I", bad_pay, 12, _header_fnv1a_32(bytes(bad_pay[:32])))
    (tmp_path / "pay.ttape").write_bytes(bad_pay)
    with pytest.raises(WeightLoaderChecksumError, match="payload FNV-1a-32 mismatch"):
        verify_ttape_container(tmp_path / "pay.ttape")

    # 2. Alignment & RAM bounds checks
    model = load_m0_model(M0_TTAPE)
    with pytest.raises(ValueError, match="must be 16-byte aligned"):
        build_m0_ddr_arena(model, base_addr=0x4000_0004)
    with pytest.raises(ValueError, match="exceeds main_ram_size"):
        build_m0_ddr_arena(model, base_addr=0x4000_0000, max_ram_bytes=256)

    # 3. DDR readback bit-flip localization (both weights and scales)
    with open_backend("ref") as drv:
        rep = load_ttape_to_ddr(M0_TTAPE, drv, verify=True)
        assert rep.verified and rep.write_mb_per_sec > 0.0
        first_sp = rep.projections["layers.0.q_proj"]

        orig_read = drv.dma_read

        def _flip_w(addr: int, n_bytes: int) -> bytes:
            b = bytearray(orig_read(addr, n_bytes))
            b[first_sp.w_addr - rep.base_addr] ^= 0x01
            return bytes(b)

        drv.dma_read = _flip_w  # type: ignore[method-assign]
        with pytest.raises(WeightLoaderChecksumError, match=r"layers\.0\.q_proj\.weights"):
            stage_m0_model_to_ddr(model, drv, verify=True)

        def _flip_s(addr: int, n_bytes: int) -> bytes:
            b = bytearray(orig_read(addr, n_bytes))
            b[first_sp.s_addr - rep.base_addr] ^= 0x01
            return bytes(b)

        drv.dma_read = _flip_s  # type: ignore[method-assign]
        with pytest.raises(WeightLoaderChecksumError, match=r"layers\.0\.q_proj\.scales"):
            stage_m0_model_to_ddr(model, drv, verify=True)

    # 4. SD-card export via CLI + corruption detection
    sd_dir = tmp_path / "sd"
    assert cli_main(["load-weights", str(M0_TTAPE), "--sd-out", str(sd_dir)]) == 0
    out_txt = capsys.readouterr().out
    assert "fatload mmc 0:1 0x40000000 m0_toy.ddr.bin" in out_txt
    bin_p = sd_dir / "m0_toy.ddr.bin"
    man_p = sd_dir / "m0_toy.ddr.json"
    assert verify_ttape_sd_image(bin_p, man_p)["model_name"] == model.config.name

    corrupted = bytearray(bin_p.read_bytes())
    corrupted[0] ^= 0x80
    bin_p.write_bytes(corrupted)
    with pytest.raises(WeightLoaderChecksumError, match="SD image"):
        verify_ttape_sd_image(bin_p, man_p)

    # Also ensure export_ttape_sd_image works directly
    rep_sd = export_ttape_sd_image(M0_TTAPE, tmp_path / "sd2")
    assert rep_sd.arena_size_bytes > 0


def test_board_client_edge_cases_serial_and_error_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover serial UARTBone, URI validation, probe timeouts, and CSR scratch mismatch."""
    with pytest.raises(ValueError, match="baudrate must be > 0"):
        _uartbone_max_write_words(0)
    with pytest.raises(ValueError, match="eb-tcp URI requires host:port"):
        _create_board_client("eb-tcp://localhost")
    with pytest.raises(ValueError, match="uart-tcp URI requires host:port"):
        _create_board_client("uart-tcp://localhost")
    with pytest.raises(ValueError, match="uart URI requires device path"):
        _create_board_client("uart://")
    with pytest.raises(RuntimeError, match="malformed Etherbone reply"):
        _decode_eb_reply(b"short", 1)
    with pytest.raises(RuntimeError, match="Etherbone wcount mismatch"):
        _decode_eb_reply(b"\x4e\x6f\x10\x44\x00\x00\x00\x00\x00\x0f\x02\x00" + b"\x00" * 12, 1)

    # UDP probe timeout on unused closed port
    s_free = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s_free.bind(("127.0.0.1", 0))
    dead_port = s_free.getsockname()[1]
    s_free.close()
    eb_dead = StdlibEtherboneClient("127.0.0.1", dead_port, timeout=0.02, retries=1, probe=True)
    with pytest.raises(TimeoutError, match="probe timed out"):
        eb_dead.open()

    eb_noprobe = StdlibEtherboneClient("127.0.0.1", dead_port, timeout=0.02, retries=1, probe=False)
    eb_noprobe.open()
    eb_noprobe.open()  # idempotent
    with pytest.raises(TimeoutError, match="UDP read timed out"):
        eb_noprobe.read(0x0)
    eb_noprobe.close()

    # Mock pyserial for uart:///dev/ttyUSB0
    class _FakeSerial:
        def __init__(self) -> None:
            self.rx = bytearray()
            self.tx = bytearray()
            self.closed = False

        def write(self, data: bytes) -> int:
            self.tx.extend(data)
            if len(self.tx) >= 6 and self.tx[0] == 0x02:
                cnt = self.tx[1]
                self.tx.clear()
                self.rx.extend(struct.pack(f">{cnt}I", *(0x53455431 for _ in range(cnt))))
            else:
                self.tx.clear()
            return len(data)

        def read(self, n: int) -> bytes:
            if not self.rx:
                return b""
            out = bytes(self.rx[:n])
            del self.rx[:n]
            return out

        def reset_input_buffer(self) -> None:
            self.rx.clear()

        def close(self) -> None:
            self.closed = True

    fake_ser = _FakeSerial()
    fake_mod = types.SimpleNamespace(serial_for_url=lambda *_a, **_kw: fake_ser)
    monkeypatch.setitem(__import__("sys").modules, "serial", fake_mod)

    with open_backend("board", board_uri="uart:///dev/ttyUSB0?baud=1000000&timeout=0.05") as drv:
        assert drv.read_csr("ctrl_scratch") == 0x53455431

    # Serial timeout path
    empty_ser = _FakeSerial()
    empty_ser.write = lambda data: len(data)  # type: ignore[method-assign]
    monkeypatch.setattr(fake_mod, "serial_for_url", lambda *_a, **_kw: empty_ser)
    ub = StdlibUARTBoneClient("/dev/ttyUSB0", timeout=0.02)
    ub.open()
    ub.open()  # idempotent
    with pytest.raises(TimeoutError, match="UARTBone serial timeout"):
        ub.read(0x0)
    ub.close()

    # Scratch link probe failure detection
    bad_ser = _FakeSerial()
    bad_ser.write = lambda data: (  # type: ignore[method-assign]
        bad_ser.rx.extend(struct.pack(">I", 0xDEAD_BEEF)) or len(data)
        if data[0] == 0x02
        else len(data)
    )
    monkeypatch.setattr(fake_mod, "serial_for_url", lambda *_a, **_kw: bad_ser)
    with pytest.raises(RuntimeError, match="CSR scratch probe failed"):
        with open_backend("board", board_uri="uart:///dev/ttyUSB0?baud=1000000"):
            pass
