from typing import Dict, List, Tuple

from .encoders import EncodedSignal
from .runtime import Runtime
from .regions import RegionManager


class SensorMapper:
    def __init__(
        self,
        runtime: Runtime,
        regions: RegionManager,
        region_id: int,
        neurons_per_band: int = 4,
        thresholds: List[float] | None = None,
    ):
        self.runtime = runtime
        self.regions = regions
        self.region_id = region_id
        self.neurons_per_band = neurons_per_band
        self.thresholds = thresholds or [0.1, 0.3, 0.5, 0.7]

        self.groups: Dict[Tuple[str, int, int], List[int]] = {}

    def _ensure_group(self, key: Tuple[str, int, int]) -> List[int]:
        if key in self.groups:
            return self.groups[key]

        group: List[int] = []

        for j in range(self.neurons_per_band):
            nid = self.runtime.neurons.new_id()
            threshold = (
                self.thresholds[j]
                if j < len(self.thresholds)
                else 0.5
            )

            self.runtime.neurons.add(
                nid,
                bias=0.0,
                threshold=threshold,
            )
            self.runtime.neurons.pin(nid)
            self.regions.assign(nid, self.region_id)
            group.append(nid)

        self.groups[key] = group
        return group

    def apply(self, encoded: EncodedSignal, gain: float = 1.0) -> None:
        if not encoded.bands:
            return

        max_energy = max(encoded.bands.values()) or 1.0

        self.regions.wake(self.region_id, 1.0)

        for key, energy in encoded.bands.items():
            group = self._ensure_group(key)
            value = (energy / max_energy) * gain

            for nid in group:
                self.runtime.stimulate(nid, value)
