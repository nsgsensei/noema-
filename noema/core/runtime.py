from typing import Callable, Dict, List, Optional, Tuple

from .store import NeuronStore, SynapseStore
from .plasticity import Plasticity
from .homeostasis import Homeostasis
from .structure import StructuralPlasticity
from .regions import RegionManager

REFRACTORY_TICKS = 2


class Runtime:
    def __init__(
        self,
        neurons: NeuronStore,
        synapses: SynapseStore,
        plasticity: Optional[Plasticity] = None,
        homeostasis: Optional[Homeostasis] = None,
        structure: Optional[StructuralPlasticity] = None,
        regions: Optional[RegionManager] = None,
        owns: Optional[Callable[[int], bool]] = None,
    ):
        self.neurons = neurons
        self.synapses = synapses
        self.plasticity = plasticity or Plasticity(synapses)
        self.homeostasis = homeostasis or Homeostasis(neurons)
        self.structure = structure or StructuralPlasticity(neurons, synapses)
        self.regions = regions
        self.owns = owns

        self.t = 0
        self.active = set()
        self.input_buffer: Dict[int, float] = {}
        self.region_input: Dict[int, float] = {}
        self.spikes: List[int] = []

    def stimulate(self, nid: int, value: float = 1.0) -> None:
        if not self.neurons.contains(nid):
            raise KeyError(f"unknown neuron: {nid}")
        self.input_buffer[nid] = self.input_buffer.get(nid, 0.0) + value
        self.active.add(nid)

    def settle(self) -> None:
        self.homeostasis.settle_all(self.t)
        self.plasticity.settle_all(self.t)

    def _region_is_active(self, neuron_index: int) -> bool:
        if self.regions is None:
            return True

        region_id = int(self.neurons.region[neuron_index])
        if region_id == 0:
            return True

        region = self.regions.regions.get(region_id)
        return bool(region and region.active)

    def _in_refractory(self, neuron_index: int) -> bool:
        last = int(self.neurons.last_spike[neuron_index])
        return last >= 0 and (self.t - last) <= REFRACTORY_TICKS

    def _competitive_region(self, neuron_index: int):
        if self.regions is None:
            return None

        region_id = int(self.neurons.region[neuron_index])
        region = self.regions.regions.get(region_id)

        if region is not None and region.max_winners > 0:
            return region
        return None

    def _fire(self, nid: int, i: int, threshold: float, gate: float) -> None:
        self.neurons.last_spike[i] = self.t
        self.neurons.energy[i] += 1.0
        self.neurons.fires[i] += 1

        new_threshold = threshold + 0.05
        max_threshold = float(self.neurons.base_threshold[i]) * 2.0
        self.neurons.threshold[i] = min(max_threshold, new_threshold)

        self.plasticity.on_source_spike(nid, self.t)
        self.plasticity.on_target_spike(nid, gate, self.t)

        source_region = int(self.neurons.region[i])

        for si in self.synapses.outgoing_for(nid):
            target = int(self.synapses.target[si])
            weight = float(self.synapses.weight[si])

            if self.owns is not None and not self.owns(target):
                continue

            self.input_buffer[target] = (
                self.input_buffer.get(target, 0.0) + weight
            )
            self.active.add(target)

            if self.regions is not None and self.neurons.contains(target):
                ti = self.neurons.index_of(target)
                target_region = int(self.neurons.region[ti])

                if target_region > 0 and target_region != source_region:
                    self.region_input[target_region] = (
                        self.region_input.get(target_region, 0.0)
                        + abs(weight)
                    )

        child = self.structure.maybe_reproduce(nid, self.t)

        if child is not None and self.regions is not None:
            if source_region > 0:
                self.regions.assign(child, source_region)

    def tick(self, modulators: Optional[Dict[str, float]] = None) -> List[int]:
        modulators = modulators or {}
        current = list(self.active)
        self.active.clear()
        self.region_input.clear()
        spikes: List[int] = []
        candidates: Dict[int, List[Tuple[float, int, int, float]]] = {}

        gate = max(
            0.0,
            modulators.get("reward", 0.0)
            + 0.5 * modulators.get("attention", 0.5)
            + 0.2 * modulators.get("novelty", 0.0),
        )

        for nid in current:
            if not self.neurons.contains(nid):
                continue

            i = self.neurons.index_of(nid)

            if not self._region_is_active(i):
                self.active.add(nid)
                continue

            self.homeostasis.catch_up(i, self.t)

            if self._in_refractory(i):
                self.input_buffer.pop(nid, None)
                continue

            region = self._competitive_region(i)

            if region is not None and self.t < region.locked_until:
                if nid not in region.winners:
                    self.input_buffer.pop(nid, None)
                    continue

            incoming = self.input_buffer.pop(nid, 0.0)
            threshold = float(self.neurons.threshold[i])

            self.neurons.surprise[i] = abs(incoming - threshold)

            soma = incoming + float(self.neurons.bias[i])

            if soma >= threshold:
                locked_winner = (
                    region is not None
                    and self.t < region.locked_until
                    and nid in region.winners
                )

                if region is None or locked_winner:
                    spikes.append(nid)
                    self._fire(nid, i, threshold, gate)
                else:
                    candidates.setdefault(region.region_id, []).append(
                        (soma - threshold, nid, i, threshold)
                    )

        for region_id, pool in candidates.items():
            region = self.regions.regions[region_id]
            pool.sort(key=lambda item: item[0], reverse=True)
            chosen = pool[:region.max_winners]

            region.winners = {item[1] for item in chosen}
            region.locked_until = self.t + region.hold_ticks + 1

            for _, nid, i, threshold in chosen:
                spikes.append(nid)
                self._fire(nid, i, threshold, gate)

        if self.regions is not None:
            for region_id, signal in self.region_input.items():
                self.regions.wake(region_id, signal)

        self.t += 1
        self.spikes = spikes
        return spikes
