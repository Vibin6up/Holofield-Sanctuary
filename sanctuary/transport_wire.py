"""Clean-room mirror of Holofield's `SanctuaryTransport` wire protocol.

Guaranteed byte-for-byte compatible with `Holofield/holofield/sanctuary_transport.py`:
  - Magic: `HLFS0001`
  - Header struct: `<8sQHHHHII`
  - SHM header struct: `<QQQI`
  - Lossless uncompressed `uint8` RGB eye tensor `(N, 2, H, W, 3)`.
"""
from __future__ import annotations

import json
import socket
import struct
import threading
import uuid
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from typing import Callable, Dict, List, Optional

import numpy as np

SANCTUARY_MAGIC = b"HLFS0001"
HEADER_FMT = "<8sQHHHHII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
SHM_HDR_FMT = "<QQQI"
SHM_HDR_SIZE = struct.calcsize(SHM_HDR_FMT)


@dataclass
class SanctuaryObservation:
    tick_id: int
    eyes_rgb: np.ndarray  # uint8 shape (n_agents, 2, H, W, 3)
    sensors: List[Dict[str, object]] = field(default_factory=list)
    weather: Dict[str, object] = field(default_factory=dict)
    flags: int = 0


@dataclass
class SanctuaryMotorPacket:
    tick_id: int
    commands: List[Dict[str, float]] = field(default_factory=list)
    visitor_cmd: Optional[Dict[str, object]] = None


def pack_observation(obs: SanctuaryObservation) -> bytes:
    eyes = np.ascontiguousarray(obs.eyes_rgb, dtype=np.uint8)
    if eyes.ndim != 5 or eyes.shape[1] != 2 or eyes.shape[4] != 3:
        raise ValueError(f"Expected eyes_rgb shape (N, 2, H, W, 3), got {eyes.shape}")
    n_agents, _, eye_h, eye_w, _ = eyes.shape
    eye_bytes = eyes.tobytes()
    meta_bytes = json.dumps(
        {"sensors": obs.sensors, "weather": obs.weather}, separators=(",", ":")
    ).encode("utf-8")
    hdr = struct.pack(
        HEADER_FMT,
        SANCTUARY_MAGIC,
        int(obs.tick_id) & 0xFFFFFFFFFFFFFFFF,
        int(n_agents),
        int(eye_h),
        int(eye_w),
        int(obs.flags),
        len(eye_bytes),
        len(meta_bytes),
    )
    return hdr + eye_bytes + meta_bytes


def unpack_observation(payload: bytes | memoryview) -> SanctuaryObservation:
    if len(payload) < HEADER_SIZE:
        raise ValueError(f"Truncated SanctuaryObservation header: {len(payload)} B")
    magic, tick_id, n_agents, eye_h, eye_w, flags, eye_nbytes, meta_nbytes = struct.unpack_from(
        HEADER_FMT, payload, 0
    )
    if magic != SANCTUARY_MAGIC:
        raise ValueError(f"Invalid SanctuaryObservation magic: {magic!r}")
    expected_eye = int(n_agents) * 2 * int(eye_h) * int(eye_w) * 3
    if int(eye_nbytes) != expected_eye:
        raise ValueError(f"Eye byte count mismatch: header={eye_nbytes} vs expected={expected_eye}")
    total_need = HEADER_SIZE + int(eye_nbytes) + int(meta_nbytes)
    if len(payload) < total_need:
        raise ValueError(f"Truncated SanctuaryObservation payload: {len(payload)} < {total_need}")
    eyes = (
        np.frombuffer(payload, dtype=np.uint8, count=expected_eye, offset=HEADER_SIZE)
        .reshape(int(n_agents), 2, int(eye_h), int(eye_w), 3)
        .copy()
    )
    meta_raw = bytes(payload[HEADER_SIZE + int(eye_nbytes) : total_need])
    meta = json.loads(meta_raw.decode("utf-8")) if meta_nbytes > 0 else {}
    return SanctuaryObservation(
        tick_id=int(tick_id),
        eyes_rgb=eyes,
        sensors=list(meta.get("sensors", [])),
        weather=dict(meta.get("weather", {})),
        flags=int(flags),
    )


class ShmRingTransport:
    def __init__(
        self,
        name: str | None = None,
        *,
        max_payload_bytes: int = 1024 * 1024,
        create: bool = True,
    ) -> None:
        self.name = name or f"holofield_sanc_{uuid.uuid4().hex[:10]}"
        self.slot_size = int(max_payload_bytes)
        self._total_size = SHM_HDR_SIZE + 2 * self.slot_size
        self._owner = bool(create)
        self._shm = shared_memory.SharedMemory(
            name=self.name, create=self._owner, size=self._total_size if self._owner else 0
        )
        if not self._owner:
            self.slot_size = (self._shm.size - SHM_HDR_SIZE) // 2
            self._total_size = self._shm.size
        self._seq = 0
        if self._owner:
            struct.pack_into(SHM_HDR_FMT, self._shm.buf, 0, 0, 0, 0, 0)

    def write(self, obs: SanctuaryObservation) -> int:
        raw = pack_observation(obs)
        if len(raw) > self.slot_size:
            raise ValueError(f"Observation ({len(raw)} B) exceeds SHM slot size ({self.slot_size} B)")
        self._seq += 1
        slot = self._seq & 1
        off = SHM_HDR_SIZE + slot * self.slot_size
        self._shm.buf[off : off + len(raw)] = raw
        struct.pack_into(SHM_HDR_FMT, self._shm.buf, 0, self._seq, int(obs.tick_id), len(raw), slot)
        return self._seq

    def read_latest(self) -> Optional[SanctuaryObservation]:
        seq, _tick_id, nbytes, slot = struct.unpack_from(SHM_HDR_FMT, self._shm.buf, 0)
        if seq == 0 or nbytes == 0:
            return None
        off = SHM_HDR_SIZE + int(slot & 1) * self.slot_size
        data = bytes(self._shm.buf[off : off + int(nbytes)])
        return unpack_observation(data)

    def close(self) -> None:
        if getattr(self, "_shm", None) is not None:
            try:
                self._shm.close()
            finally:
                if self._owner:
                    try:
                        self._shm.unlink()
                    except FileNotFoundError:
                        pass
                self._shm = None  # type: ignore[assignment]


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Sanctuary TCP peer disconnected")
        buf.extend(chunk)
    return bytes(buf)


def _send_frame(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(struct.pack("<I", len(payload)) + payload)


def _recv_frame(sock: socket.socket) -> bytes:
    (n,) = struct.unpack("<I", _recv_exact(sock, 4))
    if n > 64 * 1024 * 1024:
        raise ValueError(f"Oversized sanctuary frame: {n} B")
    return _recv_exact(sock, n)


class TcpSanctuaryServer:
    def __init__(
        self,
        step_fn: Callable[[SanctuaryMotorPacket], SanctuaryObservation],
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.step_fn = step_fn
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, int(port)))
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self.host, self.port = self._sock.getsockname()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with conn:
                while not self._stop.is_set():
                    try:
                        req_raw = _recv_frame(conn)
                    except (ConnectionError, OSError):
                        break
                    req = json.loads(req_raw.decode("utf-8"))
                    pkt = SanctuaryMotorPacket(
                        tick_id=int(req.get("tick_id", 0)),
                        commands=list(req.get("commands", [])),
                        visitor_cmd=req.get("visitor_cmd"),
                    )
                    obs = self.step_fn(pkt)
                    _send_frame(conn, pack_observation(obs))

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.5)
