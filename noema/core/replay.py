from .storage import _decode_channels
import random
from typing import List

import numpy as np

from .runtime import Runtime
from .store import SynapseStore, SYN_DEAD


class ReplayBuffer:
    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.patterns: List[List[int]] = []

    def store(self, active_ids: List[int]) -> None:
        if len(self.patterns) >= self.capacity:
            self.patterns.pop(0)
        self.patterns.append(list(active_ids))

    def sample(self, count: int = 1) -> List[List[int]]:
        if not self.patterns:
            return []
        return random.sample(
            self.patterns,
            min(count, len(self.patterns)),
        )

    def __len__(self) -> int:
        return len(self.patterns)


def concept_patterns(synapses: SynapseStore, concept_ids: List[int]) -> List[List[int]]:
    """One pattern per concept: the concept plus everything it points to."""
    patterns = []

    for concept_id in concept_ids:
        members = [concept_id]
        members += [
            int(synapses.target[si])
            for si in synapses.outgoing_for(concept_id)
        ]
        patterns.append(members)

    return patterns


class Consolidator:
    def __init__(
        self,
        runtime: Runtime,
        buffer: ReplayBuffer,
        steps: int = 3,
    ):
        self.runtime = runtime
        self.buffer = buffer
        self.steps = steps

    def replay(self, cycles: int = 1, neutral_homeostasis: bool = True) -> int:
        """Reactivate stored patterns.

        By default replay is homeostatically neutral: the activity it causes
        does not raise thresholds or build up energy, because internally
        generated spikes are not evidence that a neuron is overactive.
        Weights still learn from it.
        """
        neurons = self.runtime.neurons

        if neutral_homeostasis:
            self.runtime.settle()
            n = neurons.size
            saved_energy = neurons.energy[:n].copy()
            saved_threshold = neurons.threshold[:n].copy()

        replayed = 0

        for _ in range(cycles):
            for pattern in self.buffer.patterns:
                for nid in pattern:
                    if self.runtime.neurons.contains(nid):
                        self.runtime.stimulate(nid, value=1.0)

                for _ in range(self.steps):
                    self.runtime.tick()

                replayed += 1

        if neutral_homeostasis:
            self.runtime.settle()
            neurons.energy[:n] = saved_energy
            neurons.threshold[:n] = saved_threshold

        return replayed

    def prune(
        self,
        synapses: SynapseStore,
        threshold: float = 0.01,
    ) -> int:
        """Remove live synapses weaker than the threshold."""
        n = synapses.size
        if n == 0:
            return 0

        live = (synapses.flags[:n] & SYN_DEAD) == 0
        weak = np.abs(synapses.weight[:n]) < threshold

        for si in np.nonzero(live & weak)[0]:
            synapses.kill(int(si))

        return int((live & weak).sum())


def replay_all(registry) -> int:
    """Rebuild every tenant's network memories from the durable journal.

    Text-only rows stay journaled but are not network concepts, so they are
    skipped here; audiovisual rows replay through learn_experience.
    """
    from . import storage

    total = 0
    for tenant_id in storage.journal_tenants():
        storage.ensure_tenant(tenant_id)
        for entry in storage.journal_for(tenant_id):
            if entry["action"] != "learn":
                continue
            channels = _decode_channels(entry["channels"])
            if "audio" not in channels or "image" not in channels:
                continue
            registry.learn(tenant_id, channels, entry["label"] or "", journal=False)
            total += 1
    return total
