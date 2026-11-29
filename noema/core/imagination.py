from typing import List, Optional

from .runtime import Runtime
from .regions import RegionManager


class Imagination:
    def __init__(
        self,
        runtime: Runtime,
        regions: Optional[RegionManager] = None,
        sensory_region_id: Optional[int] = None,
        steps: int = 10,
    ):
        self.runtime = runtime
        self.regions = regions
        self.sensory_region_id = sensory_region_id
        self.steps = steps

    def recall(self, concept_id: int, steps: Optional[int] = None) -> List[int]:
        if not self.runtime.neurons.contains(concept_id):
            raise KeyError(f"unknown concept neuron: {concept_id}")

        if self.regions is not None and self.sensory_region_id is not None:
            self.regions.wake(self.sensory_region_id, 1.0)

        self.runtime.stimulate(concept_id, value=1.0)

        active = set()
        total_steps = steps if steps is not None else self.steps

        for _ in range(total_steps):
            spikes = self.runtime.tick()
            active.update(spikes)

        return sorted(active)
