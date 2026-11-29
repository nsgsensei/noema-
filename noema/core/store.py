import numpy as np
from typing import Dict, List, Set

FLAG_PROBATION = 1
FLAG_DEAD = 2
FLAG_PINNED = 4
SYN_CONSOLIDATED = 1
SYN_DEAD = 2


class NeuronStore:
    FIELDS = [
        "ids", "bias", "threshold", "base_threshold", "refractory",
        "last_spike", "energy", "surprise", "region", "level", "flags",
        "settled", "born", "fires",
    ]

    def __init__(
        self,
        capacity: int = 1024,
        id_start: int = 0,
        id_end: int = 2**64,
    ):
        if not (0 <= id_start < id_end <= 2**64):
            raise ValueError("invalid id range")

        self.capacity = capacity
        self.size = 0
        self.id_start = id_start
        self.id_end = id_end
        self._next_id = max(id_start, 1)

        self.ids = np.zeros(capacity, dtype=np.uint64)
        self.bias = np.zeros(capacity, dtype=np.float32)
        self.threshold = np.ones(capacity, dtype=np.float32)
        self.base_threshold = np.ones(capacity, dtype=np.float32)
        self.refractory = np.zeros(capacity, dtype=np.uint8)
        self.last_spike = np.full(capacity, -1, dtype=np.int64)
        self.energy = np.zeros(capacity, dtype=np.float32)
        self.surprise = np.zeros(capacity, dtype=np.float32)
        self.region = np.zeros(capacity, dtype=np.uint32)
        self.level = np.zeros(capacity, dtype=np.uint16)
        self.flags = np.zeros(capacity, dtype=np.uint8)
        self.settled = np.zeros(capacity, dtype=np.int64)
        self.born = np.zeros(capacity, dtype=np.int64)
        self.fires = np.zeros(capacity, dtype=np.uint32)

        self.id_to_index: Dict[int, int] = {}
        self.probation: Set[int] = set()

    def _grow(self) -> None:
        new_capacity = self.capacity * 2
        for name in self.FIELDS:
            old = getattr(self, name)
            new = np.zeros(new_capacity, dtype=old.dtype)
            new[:self.size] = old[:self.size]
            setattr(self, name, new)
        self.capacity = new_capacity

    def new_id(self) -> int:
        """Next unused id inside this store's block. O(1), no scanning."""
        nid = max(self._next_id, self.id_start, 1)

        while nid in self.id_to_index:
            nid += 1

        if nid >= self.id_end:
            raise OverflowError("id block exhausted")

        self._next_id = nid + 1
        return nid

    def add(self, nid: int, bias: float = 0.0, threshold: float = 1.0) -> int:
        if not (self.id_start <= nid < self.id_end):
            raise ValueError(
                f"neuron id {nid} is outside this store's block "
                f"[{self.id_start}, {self.id_end})"
            )
        if nid in self.id_to_index:
            raise ValueError(f"duplicate neuron id: {nid}")
        if self.size >= self.capacity:
            self._grow()

        i = self.size
        self.ids[i] = nid
        self.bias[i] = bias
        self.threshold[i] = threshold
        self.base_threshold[i] = threshold
        self.last_spike[i] = -1
        self.settled[i] = 0
        self.born[i] = 0
        self.fires[i] = 0
        self.flags[i] = 0
        self.id_to_index[nid] = i
        self.size += 1

        if nid >= self._next_id:
            self._next_id = nid + 1

        return i

    def pin(self, nid: int) -> None:
        """Protect an externally driven neuron from merging."""
        i = self.index_of(nid)
        self.flags[i] = int(self.flags[i]) | FLAG_PINNED

    def is_pinned(self, nid: int) -> bool:
        return bool(int(self.flags[self.index_of(nid)]) & FLAG_PINNED)

    def mark_probation(self, nid: int, t: int) -> None:
        i = self.index_of(nid)
        self.flags[i] = int(self.flags[i]) | FLAG_PROBATION
        self.born[i] = t
        self.probation.add(nid)

    def clear_probation(self, nid: int) -> None:
        i = self.index_of(nid)
        self.flags[i] = int(self.flags[i]) & ~FLAG_PROBATION & 0xFF
        self.probation.discard(nid)

    def remove(self, nid: int) -> None:
        """Tombstone a neuron. Its id is never handed out again."""
        i = self.index_of(nid)
        flags = int(self.flags[i]) | FLAG_DEAD
        self.flags[i] = flags & ~FLAG_PROBATION & 0xFF
        del self.id_to_index[nid]
        self.probation.discard(nid)

    def dead_count(self) -> int:
        return self.size - len(self.id_to_index)

    def compact(self) -> int:
        """Drop tombstoned slots. Returns how many were removed."""
        n = self.size
        keep = (self.flags[:n] & FLAG_DEAD) == 0
        kept = int(keep.sum())

        if kept == n:
            return 0

        for name in self.FIELDS:
            arr = getattr(self, name)
            arr[:kept] = arr[:n][keep]

        self.size = kept
        self.id_to_index = {
            int(nid): i for i, nid in enumerate(self.ids[:kept])
        }
        return n - kept

    def reindex(self) -> None:
        """Rebuild the id index after arrays were filled from a checkpoint."""
        n = self.size
        flags = self.flags[:n]
        alive = (flags & FLAG_DEAD) == 0

        self.id_to_index = {
            int(self.ids[i]): i for i in range(n) if alive[i]
        }
        self.probation = {
            int(self.ids[i])
            for i in range(n)
            if alive[i] and (int(flags[i]) & FLAG_PROBATION)
        }

        if n > 0:
            highest = int(self.ids[:n].max())
            self._next_id = max(self._next_id, highest + 1)

    def index_of(self, nid: int) -> int:
        return self.id_to_index[nid]

    def contains(self, nid: int) -> bool:
        return nid in self.id_to_index

    def snapshot(self) -> dict:
        return {
            "size": self.size,
            "capacity": self.capacity,
            "ids": self.ids[:self.size].tolist(),
            "bias": self.bias[:self.size].tolist(),
            "threshold": self.threshold[:self.size].tolist(),
        }


class SynapseStore:
    FIELDS = [
        "source", "target", "weight", "direction",
        "eligibility", "usage", "flags", "settled",
    ]

    def __init__(self, capacity: int = 4096):
        self.capacity = capacity
        self.size = 0

        self.source = np.zeros(capacity, dtype=np.uint64)
        self.target = np.zeros(capacity, dtype=np.uint64)
        self.weight = np.zeros(capacity, dtype=np.float32)
        self.direction = np.zeros(capacity, dtype=np.uint8)
        self.eligibility = np.zeros(capacity, dtype=np.float32)
        self.usage = np.zeros(capacity, dtype=np.uint32)
        self.flags = np.zeros(capacity, dtype=np.uint8)
        self.settled = np.zeros(capacity, dtype=np.int64)

        self.outgoing: Dict[int, List[int]] = {}
        self.incoming: Dict[int, List[int]] = {}

    def _grow(self) -> None:
        new_capacity = self.capacity * 2
        for name in self.FIELDS:
            old = getattr(self, name)
            new = np.zeros(new_capacity, dtype=old.dtype)
            new[:self.size] = old[:self.size]
            setattr(self, name, new)
        self.capacity = new_capacity

    def add(
        self,
        source: int,
        target: int,
        weight: float = 0.5,
        direction: int = 0,
    ) -> int:
        if self.size >= self.capacity:
            self._grow()

        i = self.size
        self.source[i] = source
        self.target[i] = target
        self.weight[i] = weight
        self.direction[i] = direction
        self.flags[i] = 0
        self.settled[i] = 0
        self.size += 1

        self.outgoing.setdefault(source, []).append(i)
        self.incoming.setdefault(target, []).append(i)
        return i

    def find(self, source: int, target: int, direction: int) -> int | None:
        for si in self.outgoing.get(source, []):
            if int(self.target[si]) == target and int(self.direction[si]) == direction:
                return si
        return None

    def kill(self, si: int) -> None:
        """Tombstone a synapse and unlink it from both indexes."""
        source = int(self.source[si])
        target = int(self.target[si])

        if si in self.outgoing.get(source, []):
            self.outgoing[source].remove(si)
        if si in self.incoming.get(target, []):
            self.incoming[target].remove(si)

        self.flags[si] = int(self.flags[si]) | SYN_DEAD
        self.weight[si] = 0.0
        self.eligibility[si] = 0.0

    def retarget(self, si: int, new_target: int) -> None:
        old = int(self.target[si])
        self.incoming[old].remove(si)
        self.incoming.setdefault(new_target, []).append(si)
        self.target[si] = new_target

    def resource(self, si: int, new_source: int) -> None:
        old = int(self.source[si])
        self.outgoing[old].remove(si)
        self.outgoing.setdefault(new_source, []).append(si)
        self.source[si] = new_source

    def dead_count(self) -> int:
        return int(((self.flags[:self.size] & SYN_DEAD) != 0).sum())

    def compact(self) -> int:
        """Drop tombstoned synapses and rebuild the indexes."""
        n = self.size
        keep = (self.flags[:n] & SYN_DEAD) == 0
        kept = int(keep.sum())

        if kept == n:
            return 0

        for name in self.FIELDS:
            arr = getattr(self, name)
            arr[:kept] = arr[:n][keep]

        self.size = kept
        self.rebuild_index()
        return n - kept

    def rebuild_index(self) -> None:
        self.outgoing = {}
        self.incoming = {}

        for i in range(self.size):
            if int(self.flags[i]) & SYN_DEAD:
                continue

            source = int(self.source[i])
            target = int(self.target[i])
            self.outgoing.setdefault(source, []).append(i)
            self.incoming.setdefault(target, []).append(i)

    def outgoing_for(self, nid: int) -> List[int]:
        return self.outgoing.get(nid, [])

    def incoming_for(self, nid: int) -> List[int]:
        return self.incoming.get(nid, [])

    def snapshot(self) -> dict:
        return {
            "size": self.size,
            "capacity": self.capacity,
            "source": self.source[:self.size].tolist(),
            "target": self.target[:self.size].tolist(),
            "weight": self.weight[:self.size].tolist(),
        }
