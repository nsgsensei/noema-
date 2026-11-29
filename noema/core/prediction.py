from typing import Dict, List, Set

from .store import SynapseStore


class Predictor:
    def __init__(self, synapses: SynapseStore, top_k: int = 8):
        self.synapses = synapses
        self.top_k = top_k

    def predict(self, active_ids: List[int]) -> List[int]:
        scores: Dict[int, float] = {}

        for source in active_ids:
            for si in self.synapses.outgoing_for(source):
                if int(self.synapses.direction[si]) != 0:
                    continue

                target = int(self.synapses.target[si])
                weight = float(self.synapses.weight[si])

                scores[target] = scores.get(target, 0.0) + weight

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return [target for target, _ in ranked[:self.top_k]]

    def surprise(self, active_ids: List[int], actual_ids: List[int]) -> float:
        predicted: Set[int] = set(self.predict(active_ids))
        actual: Set[int] = set(actual_ids)

        if not predicted and not actual:
            return 0.0

        union = predicted | actual
        intersection = predicted & actual

        return 1.0 - (len(intersection) / len(union))
