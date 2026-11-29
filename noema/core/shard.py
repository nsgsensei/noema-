from typing import Dict, Optional

from .store import NeuronStore, SynapseStore
from .runtime import Runtime
from .manifest import Directory, ShardManifest
from .ids import IdAllocator


class Shard:
    def __init__(self, shard_id: str, id_start: int, id_end: int):
        self.shard_id = shard_id
        self.id_start = id_start
        self.id_end = id_end

        self.neurons = NeuronStore(id_start=id_start, id_end=id_end)
        self.synapses = SynapseStore()
        self.runtime = Runtime(
            self.neurons,
            self.synapses,
            owns=self.owns,
        )

    def owns(self, nid: int) -> bool:
        return self.id_start <= nid < self.id_end


class ShardManager:
    def __init__(self):
        self.shards: Dict[str, Shard] = {}
        self.directory = Directory()
        self.allocator = IdAllocator()

    def register(self, shard: Shard, host: str = "local") -> None:
        if shard.shard_id in self.shards:
            raise ValueError(f"shard already registered: {shard.shard_id}")

        self.shards[shard.shard_id] = shard
        self.directory.register(
            ShardManifest(
                shard_id=shard.shard_id,
                id_start=shard.id_start,
                id_end=shard.id_end,
                host=host,
            )
        )

    def create_shard(
        self,
        shard_id: str,
        size: int,
        host: str = "local",
    ) -> Shard:
        block = self.allocator.reserve_block(size, shard_id)
        shard = Shard(shard_id, block.start, block.end)
        self.register(shard, host=host)
        return shard

    def shard_for(self, nid: int) -> Shard:
        manifest = self.directory.find(nid)
        if manifest is None:
            raise KeyError(f"no shard owns neuron: {nid}")
        return self.shards[manifest.shard_id]

    def add_neuron(
        self,
        nid: int,
        bias: float = 0.0,
        threshold: float = 1.0,
    ) -> int:
        shard = self.shard_for(nid)
        return shard.neurons.add(nid, bias=bias, threshold=threshold)

    def connect(
        self,
        source: int,
        target: int,
        weight: float = 0.5,
        direction: int = 0,
    ) -> int:
        shard = self.shard_for(source)
        return shard.synapses.add(
            source=source,
            target=target,
            weight=weight,
            direction=direction,
        )

    def stimulate(self, nid: int, value: float = 1.0) -> None:
        shard = self.shard_for(nid)
        shard.runtime.stimulate(nid, value)

    def tick(
        self,
        modulators: Optional[Dict[str, float]] = None,
    ) -> Dict[str, list]:
        results: Dict[str, list] = {}

        for shard_id, shard in self.shards.items():
            results[shard_id] = shard.runtime.tick(modulators)

        for shard_id, spikes in results.items():
            shard = self.shards[shard_id]

            for nid in spikes:
                for si in shard.synapses.outgoing_for(nid):
                    target = int(shard.synapses.target[si])

                    if shard.owns(target):
                        continue

                    target_shard = self.shard_for(target)
                    weight = float(shard.synapses.weight[si])
                    target_shard.runtime.stimulate(target, weight)

        return results
