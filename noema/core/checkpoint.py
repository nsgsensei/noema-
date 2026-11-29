from pathlib import Path

import numpy as np

from .shard import Shard
from .store import NeuronStore, SynapseStore
from .runtime import Runtime


NEURON_FIELDS = NeuronStore.FIELDS
SYNAPSE_FIELDS = SynapseStore.FIELDS


class Checkpoint:
    @staticmethod
    def save(shard: Shard, path: str | Path) -> None:
        shard.runtime.settle()

        data = {}

        for name in NEURON_FIELDS:
            data[f"n_{name}"] = getattr(shard.neurons, name)[:shard.neurons.size]

        for name in SYNAPSE_FIELDS:
            data[f"s_{name}"] = getattr(shard.synapses, name)[:shard.synapses.size]

        data["n_size"] = shard.neurons.size
        data["s_size"] = shard.synapses.size
        data["t"] = shard.runtime.t
        data["next_id"] = shard.neurons._next_id

        np.savez_compressed(path, **data)

    @staticmethod
    def load(shard: Shard, path: str | Path) -> None:
        with np.load(path) as data:
            n_size = int(data["n_size"])
            s_size = int(data["s_size"])

            shard.neurons = NeuronStore(
                capacity=max(1024, n_size * 2),
                id_start=shard.id_start,
                id_end=shard.id_end,
            )
            shard.synapses = SynapseStore(capacity=max(4096, s_size * 2))

            for name in NEURON_FIELDS:
                getattr(shard.neurons, name)[:n_size] = data[f"n_{name}"]

            shard.neurons.size = n_size
            shard.neurons._next_id = max(
                shard.neurons._next_id,
                int(data["next_id"]),
            )
            shard.neurons.reindex()

            for name in SYNAPSE_FIELDS:
                getattr(shard.synapses, name)[:s_size] = data[f"s_{name}"]

            shard.synapses.size = s_size
            shard.synapses.rebuild_index()

            shard.runtime = Runtime(
                shard.neurons,
                shard.synapses,
                owns=shard.owns,
            )
            shard.runtime.t = int(data["t"])
