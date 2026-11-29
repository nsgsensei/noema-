from typing import List, Tuple

from .experience import Experience
from .sensors import SensorMapper
from .wiring import Wiring


class SequenceLearner:
    def __init__(
        self,
        mapper: SensorMapper,
        wiring: Wiring,
        min_energy: float = 0.1,
        max_bands: int = 8,
    ):
        self.mapper = mapper
        self.wiring = wiring
        self.min_energy = min_energy
        self.max_bands = max_bands

        self.previous_ids: List[int] = []
        self.bound_pairs = set()

    def _top_ids(self, experience: Experience) -> List[int]:
        ids: List[int] = []

        for encoded in experience.channels.values():
            items = sorted(
                encoded.bands.items(),
                key=lambda item: item[1],
                reverse=True,
            )

            for key, energy in items:
                if energy < self.min_energy:
                    continue

                group = self.mapper.groups.get(key)
                if group:
                    ids.append(group[0])

                if len(ids) >= self.max_bands:
                    return ids

        return ids

    def observe(self, experience: Experience) -> int:
        for encoded in experience.channels.values():
            self.mapper.apply(encoded)

        current_ids = self._top_ids(experience)
        links_created = 0

        for a in self.previous_ids:
            for b in current_ids:
                if a == b:
                    continue

                pair = (min(a, b), max(a, b))
                if pair in self.bound_pairs:
                    continue

                self.wiring.connect_reciprocal(
                    a,
                    b,
                    forward_weight=0.5,
                    feedback_weight=0.5,
                )
                self.bound_pairs.add(pair)
                links_created += 1

        self.previous_ids = current_ids
        return links_created
