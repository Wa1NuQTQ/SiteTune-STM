"""Length-prefixed TCP fields with bounds checks and network byte order."""

import struct


def encode_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack(">i", len(encoded)) + encoded


def encode_string_array(values) -> bytes:
    values = tuple(values)
    payload = b"".join(encode_string(value) for value in values)
    return struct.pack(">ii", len(payload), len(values)) + payload


class ResponseReader:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.position = 0

    @property
    def remaining(self) -> int:
        return len(self.payload) - self.position

    def take(self, size: int) -> bytes:
        if size < 0 or size > self.remaining:
            raise ConnectionError("Invalid or truncated Nanonis response field")
        value = self.payload[self.position:self.position + size]
        self.position += size
        return value

    def i32(self) -> int:
        return struct.unpack(">i", self.take(4))[0]

    def u32(self) -> int:
        return struct.unpack(">I", self.take(4))[0]

    def text(self) -> str:
        try:
            return self.take(self.i32()).decode("utf-8")
        except UnicodeError as error:
            raise ConnectionError("Invalid UTF-8 in Nanonis response") from error

    def validate_count(self, count: int) -> None:
        # Every integer or length-prefixed string requires at least four bytes.
        if count < 0 or count > self.remaining // 4:
            raise ConnectionError("Invalid Nanonis response array count")

    def texts(self, count: int) -> list[str]:
        self.validate_count(count)
        return [self.text() for _ in range(count)]

    def string_array(self) -> list[str]:
        size, count = self.i32(), self.i32()
        start = self.position
        values = self.texts(count)
        if self.position - start != size:
            raise ConnectionError("Nanonis string array size does not match its contents")
        return values


def is_complete_error_trailer(payload: bytes) -> bool:
    if len(payload) < 8:
        return False
    _, description_size = struct.unpack(">Ii", payload[:8])
    return description_size >= 0 and len(payload) == 8 + description_size
