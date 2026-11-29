import random
from typing import List, Optional, Tuple

from .runtime import Runtime
from .prediction import Predictor


class CreativityEngine:
    def __init__(
        self,
        runtime: Runtime,
        predictor: Optional[Predictor] = None,
        noise: float = 0.2,
    ):
        self.runtime = runtime
        self.predictor = predictor
        self.noise = noise

    def _add_noise(self, strength: float) -> None:
        if strength <= 0.0:
            return

        ids = list(self.runtime.neurons.id_to_index.keys())
        if not ids:
            return

        count = max(1, int(len(ids) * 0.05))
        chosen = random.sample(ids, min(count, len(ids)))

        for nid in chosen:
            value = random.uniform(0.0, strength)
            self.runtime.stimulate(nid, value)

    def blend(
        self,
        concept_ids: List[int],
        steps: int = 10,
        noise: float = 0.0,
    ) -> List[int]:
        for concept_id in concept_ids:
            if not self.runtime.neurons.contains(concept_id):
                raise KeyError(f"unknown concept neuron: {concept_id}")
            self.runtime.stimulate(concept_id, value=1.0)

        self._add_noise(noise)

        active = set()

        for _ in range(steps):
            spikes = self.runtime.tick()
            active.update(spikes)

        return sorted(active)

    def wander(self, concept_ids: List[int], steps: int = 10) -> List[int]:
        return self.blend(
            concept_ids,
            steps=steps,
            noise=self.noise,
        )

    def evaluate(self, active_ids: List[int], target_ids: List[int]) -> float:
        active = set(active_ids)
        target = set(target_ids)

        if not active and not target:
            return 1.0

        union = active | target
        intersection = active & target

        return len(intersection) / len(union)

    def focus(
        self,
        concept_ids: List[int],
        target_ids: List[int],
        steps: int = 10,
    ) -> Tuple[List[int], float]:
        active = self.blend(
            concept_ids,
            steps=steps,
            noise=0.0,
        )
        score = self.evaluate(active, target_ids)
        return active, score
