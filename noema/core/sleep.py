from typing import Dict, List, Optional

from .maintenance import Maintenance
from .replay import ReplayBuffer, Consolidator
from .runtime import Runtime


class SlowMemory:
    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.patterns: List[List[int]] = []

    def store(self, pattern: List[int]) -> bool:
        """Store a pattern unless an identical one is already held."""
        if pattern in self.patterns:
            return False

        if len(self.patterns) >= self.capacity:
            self.patterns.pop(0)

        self.patterns.append(list(pattern))
        return True

    def __len__(self) -> int:
        return len(self.patterns)


class SleepCycle:
    def __init__(
        self,
        runtime: Runtime,
        fast_memory: ReplayBuffer,
        consolidator: Consolidator,
        slow_memory: SlowMemory | None = None,
        prune_threshold: float = 0.01,
        maintenance: Optional[Maintenance] = None,
        cooldown_ticks: int = 20,
    ):
        self.runtime = runtime
        self.fast_memory = fast_memory
        self.consolidator = consolidator
        self.slow_memory = (
            slow_memory if slow_memory is not None else SlowMemory()
        )
        self.prune_threshold = prune_threshold
        self.maintenance = maintenance
        self.cooldown_ticks = cooldown_ticks

    def run(self, cycles: int = 1) -> Dict:
        replayed = self.consolidator.replay(cycles)

        for pattern in self.fast_memory.patterns:
            self.slow_memory.store(pattern)

        pruned = self.consolidator.prune(
            self.runtime.synapses,
            threshold=self.prune_threshold,
        )

        report: Dict = {
            "replayed": replayed,
            "consolidated": len(self.slow_memory),
            "pruned": pruned,
        }

        if self.maintenance is not None:
            report["maintenance"] = self.maintenance.run()

        for _ in range(self.cooldown_ticks):
            self.runtime.tick()

        self.runtime.settle()
        return report
