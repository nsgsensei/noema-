from typing import Dict, List, Optional

from .regions import RegionManager
from .runtime import Runtime


class Maintenance:
    """Slow housekeeping: probation review, pruning, merging, compaction.

    Run it between bursts of activity, for example during the sleep cycle.
    It is the only code that removes neurons.
    """

    def __init__(
        self,
        runtime: Runtime,
        regions: Optional[RegionManager] = None,
        probation_ticks: int = 200,
        min_fires: int = 3,
        merge_weight_tol: float = 0.1,
        merge_bias_tol: float = 0.1,
    ):
        self.runtime = runtime
        self.regions = regions if regions is not None else runtime.regions
        self.probation_ticks = probation_ticks
        self.min_fires = min_fires
        self.merge_weight_tol = merge_weight_tol
        self.merge_bias_tol = merge_bias_tol

    @property
    def neurons(self):
        return self.runtime.neurons

    @property
    def synapses(self):
        return self.runtime.synapses

    def _forget(self, nid: int) -> None:
        """Clear every runtime and region reference to a removed neuron."""
        self.runtime.input_buffer.pop(nid, None)
        self.runtime.active.discard(nid)

        if self.regions is not None:
            for region in self.regions.regions.values():
                region.neurons.discard(nid)
                region.winners.discard(nid)

    def _remove_neuron(self, nid: int) -> None:
        for si in list(self.synapses.outgoing_for(nid)):
            self.synapses.kill(si)
        for si in list(self.synapses.incoming_for(nid)):
            self.synapses.kill(si)

        self.neurons.remove(nid)
        self._forget(nid)

    def review_probation(self) -> Dict[str, int]:
        graduated = 0
        pruned = 0
        now = self.runtime.t

        for nid in list(self.neurons.probation):
            i = self.neurons.index_of(nid)
            age = now - int(self.neurons.born[i])

            if age < self.probation_ticks:
                continue

            if int(self.neurons.fires[i]) >= self.min_fires:
                self.neurons.clear_probation(nid)
                graduated += 1
            else:
                self._remove_neuron(nid)
                pruned += 1

        return {"graduated": graduated, "pruned": pruned}

    def _signature(self, nid: int):
        if self.neurons.is_pinned(nid):
            return None

        out = self.synapses.outgoing_for(nid)
        if not out:
            return None

        i = self.neurons.index_of(nid)
        targets = frozenset(
            (int(self.synapses.target[si]), int(self.synapses.direction[si]))
            for si in out
        )
        return (int(self.neurons.region[i]), targets)

    def _input_signature(self, nid: int) -> frozenset:
        return frozenset(
            (int(self.synapses.source[si]), int(self.synapses.direction[si]))
            for si in self.synapses.incoming_for(nid)
        )

    def _similar(self, keep: int, drop: int) -> bool:
        ki = self.neurons.index_of(keep)
        di = self.neurons.index_of(drop)

        if abs(float(self.neurons.bias[ki]) - float(self.neurons.bias[di])) > self.merge_bias_tol:
            return False

        keep_inputs = self._input_signature(keep)
        drop_inputs = self._input_signature(drop)

        if keep_inputs and drop_inputs and keep_inputs != drop_inputs:
            return False

        for si in self.synapses.outgoing_for(drop):
            other = self.synapses.find(
                keep,
                int(self.synapses.target[si]),
                int(self.synapses.direction[si]),
            )
            if other is None:
                return False

            gap = abs(float(self.synapses.weight[si]) - float(self.synapses.weight[other]))
            if gap > self.merge_weight_tol:
                return False

        return True

    def merge_pair(self, keep: int, drop: int) -> None:
        """Fold `drop` into `keep`.

        Biases are averaged. Shared connections are averaged. Connections
        only `drop` had are handed to `keep`. Links between the two vanish.
        """
        ki = self.neurons.index_of(keep)
        di = self.neurons.index_of(drop)

        self.runtime.homeostasis.catch_up(ki, self.runtime.t)
        self.runtime.homeostasis.catch_up(di, self.runtime.t)

        self.neurons.bias[ki] = (
            float(self.neurons.bias[ki]) + float(self.neurons.bias[di])
        ) / 2.0
        self.neurons.energy[ki] += self.neurons.energy[di]
        self.neurons.fires[ki] += self.neurons.fires[di]

        for si in list(self.synapses.outgoing_for(drop)):
            target = int(self.synapses.target[si])
            direction = int(self.synapses.direction[si])

            if target == keep:
                self.synapses.kill(si)
                continue

            existing = self.synapses.find(keep, target, direction)

            if existing is not None:
                self.synapses.weight[existing] = (
                    float(self.synapses.weight[existing])
                    + float(self.synapses.weight[si])
                ) / 2.0
                self.synapses.kill(si)
            else:
                self.synapses.resource(si, keep)

        for si in list(self.synapses.incoming_for(drop)):
            source = int(self.synapses.source[si])
            direction = int(self.synapses.direction[si])

            if source == keep:
                self.synapses.kill(si)
                continue

            existing = self.synapses.find(source, keep, direction)

            if existing is not None:
                self.synapses.weight[existing] = (
                    float(self.synapses.weight[existing])
                    + float(self.synapses.weight[si])
                ) / 2.0
                self.synapses.kill(si)
            else:
                self.synapses.retarget(si, keep)

        self.neurons.remove(drop)
        self._forget(drop)

    def merge_duplicates(self) -> int:
        buckets: Dict[tuple, List[int]] = {}

        for nid in list(self.neurons.id_to_index.keys()):
            signature = self._signature(nid)
            if signature is not None:
                buckets.setdefault(signature, []).append(nid)

        merged = 0

        for members in buckets.values():
            if len(members) < 2:
                continue

            members.sort(
                key=lambda nid: (
                    -int(self.neurons.fires[self.neurons.index_of(nid)]),
                    nid,
                )
            )

            keep = members[0]

            for drop in members[1:]:
                if not self.neurons.contains(drop):
                    continue
                if self._signature(keep) != self._signature(drop):
                    continue
                if not self._similar(keep, drop):
                    continue

                self.merge_pair(keep, drop)
                merged += 1

        return merged

    def compact(self) -> Dict[str, int]:
        return {
            "neurons_removed": self.neurons.compact(),
            "synapses_removed": self.synapses.compact(),
        }

    def run(self, compact_ratio: float = 0.25) -> Dict[str, int]:
        report = self.review_probation()
        report["merged"] = self.merge_duplicates()

        dead_neurons = self.neurons.dead_count()
        dead_synapses = self.synapses.dead_count()

        report["neurons_removed"] = 0
        report["synapses_removed"] = 0

        too_many_neurons = (
            self.neurons.size > 0
            and dead_neurons / self.neurons.size > compact_ratio
        )
        too_many_synapses = (
            self.synapses.size > 0
            and dead_synapses / self.synapses.size > compact_ratio
        )

        if too_many_neurons or too_many_synapses:
            report.update(self.compact())

        return report
