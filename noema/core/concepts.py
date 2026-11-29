from typing import List, Tuple

from .experience import Experience
from .sensors import SensorMapper
from .regions import RegionManager
from .runtime import Runtime
from .wiring import Wiring


class ConceptBinder:
    def __init__(
        self,
        runtime: Runtime,
        regions: RegionManager,
        mapper: SensorMapper,
        wiring: Wiring,
        concept_region_id: int,
        weight: float = 0.6,
        threshold: float = 0.5,
        min_energy: float = 0.1,
        max_bands_per_modality: int = 8,
    ):
        self.runtime = runtime
        self.regions = regions
        self.mapper = mapper
        self.wiring = wiring
        self.concept_region_id = concept_region_id
        self.weight = weight
        self.threshold = threshold
        self.min_energy = min_energy
        self.max_bands_per_modality = max_bands_per_modality
        self.concepts: List[int] = []

    def _top_bands(self, encoded) -> List[Tuple[str, int, int]]:
        items = sorted(
            encoded.bands.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        return [
            key for key, energy in items if energy >= self.min_energy
        ][:self.max_bands_per_modality]

    def bind(self, experience: Experience) -> int:
        for encoded in experience.channels.values():
            self.mapper.apply(encoded)

        concept_id = self.runtime.neurons.new_id()
        self.runtime.neurons.add(
            concept_id,
            bias=0.0,
            threshold=self.threshold,
        )
        self.regions.assign(concept_id, self.concept_region_id)

        for encoded in experience.channels.values():
            for key in self._top_bands(encoded):
                group = self.mapper.groups.get(key)
                if not group:
                    continue

                self.wiring.connect_reciprocal(
                    group[0],
                    concept_id,
                    forward_weight=self.weight,
                    feedback_weight=self.weight,
                )

        self.concepts.append(concept_id)
        return concept_id
