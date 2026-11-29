from dataclasses import dataclass
from typing import Dict

MAX_ID = 2**64 - 1


@dataclass(frozen=True)
class IdBlock:
    start: int
    size: int
    owner: str

    @property
    def end(self) -> int:
        return self.start + self.size


class IdAllocator:
    def __init__(self, start: int = 1):
        if start < 1 or start > MAX_ID:
            raise ValueError("start must be a valid 64-bit id")
        self._next = start
        self._blocks: Dict[str, IdBlock] = {}
        self._cursors: Dict[str, int] = {}

    def reserve_block(self, size: int, owner: str) -> IdBlock:
        if size <= 0:
            raise ValueError("block size must be positive")
        if owner in self._blocks:
            raise ValueError(f"owner already has a block: {owner}")
        if self._next + size > MAX_ID:
            raise OverflowError("64-bit id space exhausted")

        block = IdBlock(self._next, size, owner)
        self._next += size
        self._blocks[owner] = block
        self._cursors[owner] = block.start
        return block

    def allocate(self, owner: str) -> int:
        if owner not in self._blocks:
            raise KeyError(f"unknown owner: {owner}")

        block = self._blocks[owner]
        cursor = self._cursors[owner]

        if cursor >= block.end:
            raise OverflowError(f"block exhausted for owner: {owner}")

        self._cursors[owner] = cursor + 1
        return cursor

    def block_for(self, owner: str) -> IdBlock:
        return self._blocks[owner]
