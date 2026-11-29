import os
import tempfile
from typing import Callable, Dict, List

from .shard import Shard
from .checkpoint import Checkpoint


class GoldenMemories:
    def __init__(self):
        self.patterns: List[List[int]] = []

    def add(self, pattern: List[int]) -> None:
        self.patterns.append(list(pattern))

    def retention(self, active_ids: List[int]) -> float:
        if not self.patterns:
            return 1.0

        active = set(active_ids)
        scores = []

        for pattern in self.patterns:
            target = set(pattern)
            if not target:
                scores.append(1.0)
                continue
            scores.append(len(target & active) / len(target))

        return sum(scores) / len(scores)


class ShadowTrainer:
    def __init__(
        self,
        shard: Shard,
        train_fn: Callable[[Shard], None],
        score_fn: Callable[[Shard], float],
        min_improvement: float = 0.0,
    ):
        self.shard = shard
        self.train_fn = train_fn
        self.score_fn = score_fn
        self.min_improvement = min_improvement

    def run(self) -> Dict[str, float | bool]:
        baseline = float(self.score_fn(self.shard))

        shadow = Shard(
            self.shard.shard_id,
            self.shard.id_start,
            self.shard.id_end,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "shadow.npz")

            Checkpoint.save(self.shard, path)
            Checkpoint.load(shadow, path)

            self.train_fn(shadow)

            candidate = float(self.score_fn(shadow))
            promoted = candidate >= baseline + self.min_improvement

            if promoted:
                Checkpoint.save(shadow, path)
                Checkpoint.load(self.shard, path)

        return {
            "baseline": baseline,
            "candidate": candidate,
            "promoted": promoted,
        }
