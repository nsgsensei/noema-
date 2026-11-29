from dataclasses import dataclass
from typing import Dict, List
import random

from .store import SynapseStore


@dataclass
class Neuromodulators:
    reward: float = 0.0
    attention: float = 0.5
    novelty: float = 0.0


class ActionSelector:
    def __init__(
        self,
        synapses: SynapseStore,
        action_ids: List[int],
        epsilon: float = 0.1,
    ):
        self.synapses = synapses
        self.action_ids = list(action_ids)
        self.epsilon = epsilon

        if not self.action_ids:
            raise ValueError("action_ids cannot be empty")

    def scores(self, active_ids: List[int]) -> Dict[int, float]:
        scores = {aid: 0.0 for aid in self.action_ids}

        for source in active_ids:
            for si in self.synapses.outgoing_for(source):
                if int(self.synapses.direction[si]) != 0:
                    continue

                target = int(self.synapses.target[si])
                if target in scores:
                    scores[target] += float(self.synapses.weight[si])

        return scores

    def select(self, active_ids: List[int]) -> int:
        if random.random() < self.epsilon:
            return random.choice(self.action_ids)

        scores = self.scores(active_ids)
        return max(scores, key=scores.get)


class RewardLearner:
    def __init__(self, synapses: SynapseStore, rate: float = 0.01):
        self.synapses = synapses
        self.rate = rate

    def reinforce(
        self,
        active_ids: List[int],
        action_id: int,
        reward: float,
    ) -> int:
        if reward == 0.0:
            return 0

        updated = 0

        for source in active_ids:
            for si in self.synapses.outgoing_for(source):
                if int(self.synapses.direction[si]) != 0:
                    continue

                if int(self.synapses.target[si]) != action_id:
                    continue

                delta = self.rate * reward
                new_weight = float(self.synapses.weight[si]) + delta
                self.synapses.weight[si] = max(-2.0, min(2.0, new_weight))
                updated += 1

        return updated
