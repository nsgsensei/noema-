import random

from .store import NeuronStore, SynapseStore


class StructuralPlasticity:
    def __init__(
        self,
        neurons: NeuronStore,
        synapses: SynapseStore,
        surprise_threshold: float = 0.8,
        energy_threshold: float = 5.0,
        mutation: float = 0.01,
        max_probation: int = 1000,
    ):
        self.neurons = neurons
        self.synapses = synapses
        self.surprise_threshold = surprise_threshold
        self.energy_threshold = energy_threshold
        self.mutation = mutation
        self.max_probation = max_probation

    def maybe_reproduce(self, parent_id: int, t: int = 0) -> int | None:
        if not self.neurons.contains(parent_id):
            return None

        if self.neurons.is_pinned(parent_id):
            return None

        if len(self.neurons.probation) >= self.max_probation:
            return None

        i = self.neurons.index_of(parent_id)

        if float(self.neurons.surprise[i]) < self.surprise_threshold:
            return None

        if float(self.neurons.energy[i]) < self.energy_threshold:
            return None

        child_id = self.neurons.new_id()

        ci = self.neurons.add(
            child_id,
            bias=float(self.neurons.bias[i]),
            threshold=float(self.neurons.base_threshold[i]),
        )
        self.neurons.region[ci] = self.neurons.region[i]
        self.neurons.mark_probation(child_id, t)

        for si in list(self.synapses.outgoing_for(parent_id)):
            target = int(self.synapses.target[si])
            weight = float(self.synapses.weight[si])
            weight += random.uniform(-self.mutation, self.mutation)
            direction = int(self.synapses.direction[si])

            self.synapses.add(
                source=child_id,
                target=target,
                weight=weight,
                direction=direction,
            )

        self.neurons.energy[i] = 0.0
        return child_id
