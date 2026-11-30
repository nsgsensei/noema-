from dataclasses import dataclass
from typing import Dict, List, Optional

from .network import (
    TenantNetwork,
    build_network,
    learn_experience,
    recall_accuracy,
)


@dataclass
class SharedBase:
    """A read-only base network that tenants can copy concepts from.

    The base is never modified. Each tenant gets its own overlay network with
    copies of the base concepts, so private learning cannot leak back.
    """

    network: TenantNetwork

    @property
    def sensor_keys(self) -> List[tuple]:
        return list(self.network.mapper.groups.keys())

    @property
    def base_concepts(self) -> List[int]:
        return list(self.network.binder.concepts)

    def new_overlay(self) -> "TenantOverlay":
        overlay = build_network(competition=True)

        for key in self.sensor_keys:
            overlay.mapper._ensure_group(key)

        overlay.runtime.regions.wake(overlay.mapper.region_id, 1.0)

        for concept_id in self.base_concepts:
            self._copy_concept(overlay, concept_id)

        overlay.truth = list(self.network.truth)
        overlay.truth_channels = list(self.network.truth_channels)
        overlay.new_from = len(overlay.truth)

        return TenantOverlay(self, overlay)

    def _sensor_key_for(self, nid: int) -> Optional[tuple]:
        for key, group in self.network.mapper.groups.items():
            if nid in group:
                return key
        return None

    def _copy_concept(self, overlay: TenantNetwork, concept_id: int) -> None:
        base = self.network
        i = base.runtime.neurons.index_of(concept_id)

        new_id = overlay.runtime.neurons.new_id()
        overlay.runtime.neurons.add(
            new_id,
            bias=float(base.runtime.neurons.bias[i]),
            threshold=float(base.runtime.neurons.base_threshold[i]),
        )
        overlay.runtime.regions.assign(new_id, overlay.binder.concept_region_id)

        for si in base.runtime.synapses.outgoing_for(concept_id):
            target = int(base.runtime.synapses.target[si])
            key = self._sensor_key_for(target)
            if key is None:
                continue
            group = overlay.mapper.groups.get(key)
            if not group:
                continue
            overlay.runtime.synapses.add(
                new_id,
                group[0],
                float(base.runtime.synapses.weight[si]),
                int(base.runtime.synapses.direction[si]),
            )

        for si in base.runtime.synapses.incoming_for(concept_id):
            source = int(base.runtime.synapses.source[si])
            key = self._sensor_key_for(source)
            if key is None:
                continue
            group = overlay.mapper.groups.get(key)
            if not group:
                continue
            overlay.runtime.synapses.add(
                group[0],
                new_id,
                float(base.runtime.synapses.weight[si]),
                int(base.runtime.synapses.direction[si]),
            )

        overlay.binder.concepts.append(new_id)


@dataclass
class TenantOverlay:
    base: SharedBase
    network: TenantNetwork

    def learn(self, channels: Dict[str, object], label: str = "") -> int:
        return learn_experience(self.network, channels, label)

    def recall_accuracy(self, indices=None) -> float:
        return recall_accuracy(self.network, indices)

    def base_memory_count(self) -> int:
        return len(self.base.network.truth)

    def private_memory_count(self) -> int:
        return len(self.network.truth) - self.base_memory_count()

    def relabel(self, index: int, label: str) -> None:
        base_count = self.base_memory_count()
        if index < base_count or index >= len(self.network.truth):
            raise ValueError("private memory index out of range")
        _, audio_key, image_keys = self.network.truth[index]
        self.network.truth[index] = (label, audio_key, image_keys)

    def forget(self, index: int) -> None:
        base_count = self.base_memory_count()
        if index < base_count or index >= len(self.network.truth):
            raise ValueError("private memory index out of range")
        del self.network.truth[index]

    def private_memories(self) -> list:
        count = self.private_memory_count()
        if count <= 0:
            return []
        truth = self.network.truth
        if isinstance(truth, dict):
            items = list(truth.items())
        else:
            items = [
                (index, value[0] if isinstance(value, tuple) else value)
                for index, value in enumerate(truth)
            ]
        return [
            {"index": index, "label": label}
            for index, label in items[-count:]
        ]

