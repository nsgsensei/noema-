from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class ShardManifest:
    shard_id: str
    id_start: int
    id_end: int
    host: str
    status: str = "active"
    version: int = 1


class Directory:
    def __init__(self):
        self._shards: Dict[str, ShardManifest] = {}

    def register(self, manifest: ShardManifest) -> None:
        if manifest.id_start >= manifest.id_end:
            raise ValueError("invalid id range")
        if manifest.shard_id in self._shards:
            raise ValueError(f"shard already registered: {manifest.shard_id}")
        self._shards[manifest.shard_id] = manifest

    def find(self, neuron_id: int) -> Optional[ShardManifest]:
        for shard in self._shards.values():
            if shard.id_start <= neuron_id < shard.id_end:
                return shard
        return None

    def get(self, shard_id: str) -> ShardManifest:
        return self._shards[shard_id]

    def all(self):
        return list(self._shards.values())
