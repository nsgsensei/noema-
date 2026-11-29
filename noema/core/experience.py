from dataclasses import dataclass
from typing import Dict, List, Tuple

from .encoders import EncodedSignal
from .sensors import SensorMapper
from .wiring import Wiring


@dataclass
class Experience:
    channels: Dict[str, EncodedSignal]
    timestamp: int = 0


class CrossModalBinder:
    def __init__(
        self,
        mapper: SensorMapper,
        wiring: Wiring,
        min_energy: float = 0.1,
        max_bands_per_modality: int = 8,
    ):
        self.mapper = mapper
        self.wiring = wiring
        self.min_energy = min_energy
        self.max_bands_per_modality = max_bands_per_modality
        self.bound_pairs = set()

    def _top_bands(self, encoded: EncodedSignal) -> List[Tuple[str, int, int]]:
        items = sorted(
            encoded.bands.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            key for key, energy in items
            if energy >= self.min_energy
        ][:self.max_bands_per_modality]

    def bind(self, experience: Experience) -> int:
        for encoded in experience.channels.values():
            self.mapper.apply(encoded)

        top: Dict[str, List[Tuple[str, int, int]]] = {
            modality: self._top_bands(encoded)
            for modality, encoded in experience.channels.items()
        }

        modalities = list(top.keys())
        links_created = 0

        for i in range(len(modalities)):
            for j in range(i + 1, len(modalities)):
                a_mod = modalities[i]
                b_mod = modalities[j]

                for a_key in top[a_mod]:
                    for b_key in top[b_mod]:
                        a_group = self.mapper.groups.get(a_key)
                        b_group = self.mapper.groups.get(b_key)

                        if not a_group or not b_group:
                            continue

                        a_id = a_group[0]
                        b_id = b_group[0]

                        pair = (min(a_id, b_id), max(a_id, b_id))
                        if pair in self.bound_pairs:
                            continue

                        self.wiring.connect_reciprocal(
                            a_id,
                            b_id,
                            forward_weight=0.5,
                            feedback_weight=0.5,
                        )
                        self.bound_pairs.add(pair)
                        links_created += 1

        return links_created
