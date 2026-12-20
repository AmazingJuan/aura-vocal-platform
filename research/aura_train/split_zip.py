"""Reads the members of a zip archive split over several files, which zipfile rejects."""

import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import BinaryIO

_END = b"PK\x05\x06"
_ENTRY = b"PK\x01\x02"
_UNSET = 0xFFFFFFFF


@dataclass(frozen=True)
class Member:
    name: str
    method: int
    compressed_size: int
    size: int
    crc: int
    part: int
    offset: int


def _zip64_values(extra: bytes) -> list[int]:
    while len(extra) >= 4:
        kind, length = struct.unpack_from("<HH", extra)
        if kind == 1:
            count = length // 8
            return list(struct.unpack_from(f"<{count}Q", extra, 4))
        extra = extra[4 + length :]
    return []


class SplitZip:
    """`parts` are the open files in order: .z01, .z02, ..., .zip."""

    def __init__(self, parts: Sequence[BinaryIO]) -> None:
        self._parts = parts
        self._sizes = [part.seek(0, 2) for part in parts]
        self.members = self._read_directory()

    def _read(self, part: int, offset: int, count: int) -> bytes:
        chunks = []
        while count > 0:
            if part >= len(self._parts):
                raise ValueError("the archive is truncated")
            take = min(count, self._sizes[part] - offset)
            if take > 0:
                self._parts[part].seek(offset)
                chunk = self._parts[part].read(take)
                if len(chunk) != take:
                    raise ValueError("the archive is truncated")
                chunks.append(chunk)
                count -= take
            part, offset = part + 1, 0
        return b"".join(chunks)

    def _read_directory(self) -> dict[str, Member]:
        last = len(self._parts) - 1
        tail_size = min(self._sizes[last], 65557)
        tail = self._read(last, self._sizes[last] - tail_size, tail_size)
        end = tail.rfind(_END)
        if end < 0:
            raise ValueError("no end-of-directory record")
        directory_part, _, _, size, offset = struct.unpack_from("<HHHII", tail, end + 6)
        if _UNSET in (size, offset) or directory_part > last:
            raise ValueError("unsupported directory layout")
        data = self._read(directory_part, offset, size)
        members = {}
        cursor = 0
        while data[cursor : cursor + 4] == _ENTRY:
            method = struct.unpack_from("<H", data, cursor + 10)[0]
            crc, packed, unpacked = struct.unpack_from("<III", data, cursor + 16)
            name_size, extra_size, comment_size, part = struct.unpack_from(
                "<HHHH", data, cursor + 28
            )
            offset = struct.unpack_from("<I", data, cursor + 42)[0]
            start = cursor + 46
            name = data[start : start + name_size].decode()
            wide = _zip64_values(data[start + name_size : start + name_size + extra_size])
            if unpacked == _UNSET:
                unpacked = wide.pop(0)
            if packed == _UNSET:
                packed = wide.pop(0)
            if offset == _UNSET:
                offset = wide.pop(0)
            members[name] = Member(name, method, packed, unpacked, crc, part, offset)
            cursor = start + name_size + extra_size + comment_size
        return members

    def read(self, name: str) -> bytes:
        member = self.members[name]
        header = self._read(member.part, member.offset, 30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError(f"{name}: bad local header")
        name_size, extra_size = struct.unpack_from("<HH", header, 26)
        skip = 30 + name_size + extra_size
        data = self._read(member.part, member.offset, skip + member.compressed_size)[skip:]
        if member.method == 8:
            data = zlib.decompress(data, -zlib.MAX_WBITS)
        elif member.method != 0:
            raise ValueError(f"{name}: unsupported compression {member.method}")
        if len(data) != member.size or zlib.crc32(data) != member.crc:
            raise ValueError(f"{name}: checksum mismatch")
        return data
