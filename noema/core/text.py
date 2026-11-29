from typing import List

from .encoders import EncodedSignal
from .sensors import SensorMapper


class ByteEncoder:
    def encode(self, data: bytes) -> EncodedSignal:
        bands = {}

        for byte_index, byte in enumerate(data):
            for bit_index in range(8):
                value = (byte >> bit_index) & 1
                bands[("byte", byte_index, bit_index)] = float(value)

        return EncodedSignal(bands=bands)


class ByteDecoder:
    def __init__(self, mapper: SensorMapper, threshold: float = 0.5):
        self.mapper = mapper
        self.threshold = threshold

    def _ratio(self, group: List[int], active: set) -> float:
        if not group:
            return 0.0
        return sum(1 for nid in group if nid in active) / len(group)

    def decode(self, active_ids: List[int], byte_length: int) -> bytes:
        active = set(active_ids)
        output = bytearray()

        for byte_index in range(byte_length):
            byte = 0

            for bit_index in range(8):
                key = ("byte", byte_index, bit_index)
                group = self.mapper.groups.get(key)

                if group and self._ratio(group, active) >= self.threshold:
                    byte |= (1 << bit_index)

            output.append(byte)

        return bytes(output)


class TextEncoder:
    def __init__(self):
        self.byte_encoder = ByteEncoder()

    def encode(self, text: str) -> EncodedSignal:
        return self.byte_encoder.encode(text.encode("utf-8"))


class TextDecoder:
    def __init__(self, mapper: SensorMapper, threshold: float = 0.5):
        self.byte_decoder = ByteDecoder(mapper, threshold)

    def decode(self, active_ids: List[int], byte_length: int) -> str:
        data = self.byte_decoder.decode(active_ids, byte_length)
        return data.decode("utf-8", errors="replace")
