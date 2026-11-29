from dataclasses import dataclass, field
from typing import Dict, List, Set

from .store import NeuronStore


@dataclass
class Region:
    region_id: int
    name: str
    gate_threshold: float = 0.5
    max_winners: int = 0
    hold_ticks: int = 0
    active: bool = False
    locked_until: int = -1
    winners: Set[int] = field(default_factory=set)
    neurons: Set[int] = field(default_factory=set)


class RegionManager:
    def __init__(self, neurons: NeuronStore):
        self.neurons = neurons
        self.regions: Dict[int, Region] = {}
        self.next_region_id = 1

    def create_region(
        self,
        name: str,
        gate_threshold: float = 0.5,
        max_winners: int = 0,
        hold_ticks: int = 0,
    ) -> int:
        rid = self.next_region_id
        self.next_region_id += 1
        self.regions[rid] = Region(
            region_id=rid,
            name=name,
            gate_threshold=gate_threshold,
            max_winners=max_winners,
            hold_ticks=hold_ticks,
        )
        return rid

    def assign(self, neuron_id: int, region_id: int) -> None:
        if region_id not in self.regions:
            raise KeyError(f"unknown region: {region_id}")
        if not self.neurons.contains(neuron_id):
            raise KeyError(f"unknown neuron: {neuron_id}")

        i = self.neurons.index_of(neuron_id)
        old_region = int(self.neurons.region[i])

        if old_region in self.regions:
            self.regions[old_region].neurons.discard(neuron_id)

        self.neurons.region[i] = region_id
        self.regions[region_id].neurons.add(neuron_id)

    def wake(self, region_id: int, signal: float) -> bool:
        if region_id not in self.regions:
            raise KeyError(f"unknown region: {region_id}")

        region = self.regions[region_id]
        region.active = signal >= region.gate_threshold
        return region.active

    def sleep(self, region_id: int) -> None:
        if region_id in self.regions:
            self.regions[region_id].active = False

    def active_regions(self) -> List[int]:
        return [
            rid for rid, region in self.regions.items()
            if region.active
        ]

    def neurons_in(self, region_id: int) -> Set[int]:
        if region_id not in self.regions:
            raise KeyError(f"unknown region: {region_id}")
        return set(self.regions[region_id].neurons)
