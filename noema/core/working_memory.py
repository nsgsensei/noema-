from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class Goal:
    goal_id: int
    description: str
    priority: float = 1.0
    status: str = "active"


class GoalStack:
    def __init__(self, max_depth: int = 8):
        self.max_depth = max_depth
        self._stack: List[Goal] = []

    def push(self, goal: Goal) -> None:
        for existing in self._stack:
            if existing.goal_id == goal.goal_id:
                raise ValueError(f"goal already on stack: {goal.goal_id}")

        if len(self._stack) >= self.max_depth:
            raise OverflowError("goal stack is full")

        self._stack.append(goal)

    def pop(self) -> Optional[Goal]:
        if not self._stack:
            return None
        return self._stack.pop()

    def peek(self) -> Optional[Goal]:
        if not self._stack:
            return None
        return self._stack[-1]

    def contains(self, goal_id: int) -> bool:
        return any(goal.goal_id == goal_id for goal in self._stack)

    def depth(self) -> int:
        return len(self._stack)

    def snapshot(self) -> List[dict]:
        return [
            {
                "goal_id": goal.goal_id,
                "description": goal.description,
                "priority": goal.priority,
                "status": goal.status,
            }
            for goal in self._stack
        ]


class WorkingMemory:
    def __init__(self, decay: float = 0.9):
        self.decay_rate = decay
        self.items: Dict[int, float] = {}

    def hold(self, neuron_id: int, strength: float = 1.0) -> None:
        current = self.items.get(neuron_id, 0.0)
        self.items[neuron_id] = min(1.0, current + strength)

    def release(self, neuron_id: int) -> None:
        self.items.pop(neuron_id, None)

    def decay(self) -> None:
        for neuron_id in list(self.items.keys()):
            value = self.items[neuron_id] * self.decay_rate
            if value < 0.01:
                del self.items[neuron_id]
            else:
                self.items[neuron_id] = value

    def active(self, threshold: float = 0.1) -> List[int]:
        return [
            neuron_id
            for neuron_id, strength in self.items.items()
            if strength >= threshold
        ]

    def clear(self) -> None:
        self.items.clear()
