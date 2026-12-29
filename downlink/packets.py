"""Application-level bit accounting for D1. No network or model execution."""
from dataclasses import dataclass
from binascii import crc_hqx
from collections.abc import Mapping
import math

BLOCKS = 64
TILE_SIDE = 16  # 8 m / 0.5 m; a 128 x 128 grid has 8 x 8 such regions.
BLOCK_BYTES = TILE_SIDE * TILE_SIDE * 4 * 4 // 8
ENTRY_BYTES = 1 + BLOCK_BYTES
HEADER_BYTES = 8
REQUEST_LIMIT = 8
MAX_USERS = 5


def bits(count: int) -> int:
    if not 0 <= count <= BLOCKS:
        raise ValueError("invalid number of spatial blocks")
    return 8 * (HEADER_BYTES + count * ENTRY_BYTES) if count else 0


def capacity_to_blocks(capacity: int) -> int:
    if capacity < 0:
        raise ValueError("negative bit budget")
    return min(BLOCKS, max(0, (capacity // 8 - HEADER_BYTES) // ENTRY_BYTES))


def quantize(features: list[float], lo: float, hi: float) -> bytes:
    """One spatial tile, row/column/channel order. Range fixed offline."""
    if len(features) != BLOCK_BYTES * 2 or not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError("invalid tile or range")
    if not all(math.isfinite(x) for x in features):
        raise ValueError("nonfinite feature")
    q = [round(15 * min(1.0, max(0.0, (x - lo) / (hi - lo)))) for x in features]
    return bytes((u << 4) | v for u, v in zip(q[::2], q[1::2]))


def dequantize(payload: bytes, lo: float, hi: float) -> list[float]:
    if len(payload) != BLOCK_BYTES or not lo < hi:
        raise ValueError("invalid payload or range")
    return [lo + v * (hi - lo) / 15 for x in payload for v in (x >> 4, x & 15)]


@dataclass(frozen=True)
class Request:
    """Only these fields may travel from a vehicle to the transmitter."""
    vehicle: int
    frame: int
    pose_u16: tuple[int, int, int]
    items: tuple[tuple[int, int], ...]

    def encode(self) -> bytes:
        if not 1 <= self.vehicle <= MAX_USERS or not 0 <= self.frame < 65536:
            raise ValueError("unknown receiver or frame")
        if len(self.items) > REQUEST_LIMIT or len(set(b for b, _ in self.items)) != len(self.items):
            raise ValueError("duplicate or too many requests")
        if len(self.pose_u16) != 3 or any(not 0 <= x < 65536 for x in self.pose_u16):
            raise ValueError("invalid pose")
        if any(not 0 <= b < BLOCKS or not 0 <= level <= 3 for b, level in self.items):
            raise ValueError("invalid request")
        header = self.frame.to_bytes(2, 'big') + bytes([(self.vehicle << 5) | len(self.items)])
        body = b''.join(x.to_bytes(2, 'big') for x in self.pose_u16)
        body += bytes((b << 2) | level for b, level in self.items)
        return header + bytes([sum(header + body) % 256]) + body

    @classmethod
    def decode(cls, packet: bytes):
        if len(packet) < 10 or sum(packet[:3] + packet[4:]) % 256 != packet[3]:
            raise ValueError("invalid demand header or checksum")
        if len(packet) != 10 + (packet[2] & 31):
            raise ValueError("invalid demand count")
        result = cls(packet[2] >> 5, int.from_bytes(packet[:2], "big"),
                     tuple(int.from_bytes(packet[i:i+2], "big") for i in (4,6,8)),
                     tuple((v >> 2, v & 3) for v in packet[10:]))
        if result.encode() != packet:
            raise ValueError("noncanonical demand packet")
        return result


def pack(frame: int, slot: int, users: tuple[int, ...], tiles: Mapping[int, bytes]) -> bytes:
    """Serialize the common or a private payload. The CRC is not an error curve."""
    if not tiles:
        return b''
    if not 0 <= frame < 65536 or not 1 <= slot <= 40:
        raise ValueError("frame or slot outside D1")
    if not users or len(set(users)) != len(users) or any(not 1 <= u <= MAX_USERS for u in users):
        raise ValueError("invalid user list")
    mask = sum(1 << (u - 1) for u in users)
    head = ((frame << 32) | (slot << 26) | (mask << 21) |
            (len(tiles) << 14) | (1 << 12)).to_bytes(6, 'big')
    body = bytearray()
    for block, payload in tiles.items():
        if not 0 <= block < BLOCKS or len(payload) != BLOCK_BYTES:
            raise ValueError("invalid spatial tile")
        body.append(block << 2)
        body.extend(payload)
    crc = crc_hqx(head + body, 0xffff).to_bytes(2, 'big')
    return head + crc + body


def unpack(packet: bytes):
    """Reject corrupted, incomplete and duplicate records."""
    if not packet:
        return None
    head, crc, body = packet[:6], packet[6:8], packet[8:]
    if len(packet) < 8 or crc_hqx(head + body, 0xffff) != int.from_bytes(crc, 'big'):
        raise ValueError("header or CRC")
    h = int.from_bytes(head, 'big')
    count = (h >> 14) & 127
    slot = (h >> 26) & 63
    mask = (h >> 21) & 31
    if not mask or not 1 <= slot <= 40 or h & 16383 != 4096 or len(packet)*8 != bits(count):
        raise ValueError("invalid D1 header")
    tiles = {}
    for pos in range(0,len(body),ENTRY_BYTES):
        block = body[pos] >> 2
        if block in tiles or body[pos] & 3:
            raise ValueError("duplicate or unknown tile")
        tiles[block] = body[pos+1:pos+ENTRY_BYTES]
    return h >> 32, slot, tuple(i+1 for i in range(5) if mask & (1 << i)), tiles
