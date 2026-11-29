from dataclasses import dataclass
from typing import Callable, Dict, List


@dataclass
class Check:
    name: str
    fn: Callable[[], float]
    threshold: float


class Scorecard:
    def __init__(self):
        self.checks: List[Check] = []

    def register(
        self,
        name: str,
        fn: Callable[[], float],
        threshold: float = 0.5,
    ) -> None:
        if any(c.name == name for c in self.checks):
            raise ValueError(f"check already registered: {name}")
        self.checks.append(Check(name, fn, threshold))

    def run(self) -> Dict:
        results = {}

        for check in self.checks:
            try:
                score = float(check.fn())
            except Exception:
                score = 0.0

            score = max(0.0, min(1.0, score))
            results[check.name] = {
                "score": score,
                "threshold": check.threshold,
                "passed": score >= check.threshold,
            }

        return {
            "results": results,
            "passed": all(r["passed"] for r in results.values()),
        }


def completion_score(recalled: List[int], pattern: List[int]) -> float:
    target = set(pattern)
    if not target:
        return 1.0
    return len(target & set(recalled)) / len(target)


def retention_score(before: float, after: float) -> float:
    if before <= 0.0:
        return 1.0
    return min(1.0, after / before)


def cost_score(spike_count: int, budget: int) -> float:
    if budget <= 0:
        return 0.0
    if spike_count <= budget:
        return 1.0
    return budget / spike_count
