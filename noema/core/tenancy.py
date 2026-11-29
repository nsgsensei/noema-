from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .working_memory import WorkingMemory
from .replay import ReplayBuffer


@dataclass
class Tenant:
    tenant_id: str
    memory: WorkingMemory = field(default_factory=WorkingMemory)
    replay: ReplayBuffer = field(default_factory=ReplayBuffer)
    quota: int = 1000


class TenantRegistry:
    def __init__(self):
        self.tenants: Dict[str, Tenant] = {}

    def create(self, tenant_id: str, quota: int = 1000) -> Tenant:
        if tenant_id in self.tenants:
            raise ValueError(f"tenant already exists: {tenant_id}")

        tenant = Tenant(tenant_id=tenant_id, quota=quota)
        self.tenants[tenant_id] = tenant
        return tenant

    def get(self, tenant_id: str) -> Tenant:
        if tenant_id not in self.tenants:
            raise KeyError(f"unknown tenant: {tenant_id}")
        return self.tenants[tenant_id]

    def delete(self, tenant_id: str) -> None:
        self.tenants.pop(tenant_id, None)

    def all(self) -> List[Tenant]:
        return list(self.tenants.values())


@dataclass
class LearningEvent:
    tenant_id: str
    active_ids: List[int]
    reward: float = 0.0
    timestamp: int = 0


class LearningQueue:
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self.events: List[LearningEvent] = []

    def put(self, event: LearningEvent) -> None:
        if len(self.events) >= self.max_size:
            raise OverflowError("learning queue is full")
        self.events.append(event)

    def drain(self, batch_size: int = 100) -> List[LearningEvent]:
        batch = self.events[:batch_size]
        self.events = self.events[batch_size:]
        return batch

    def qsize(self) -> int:
        return len(self.events)


class LearningConsolidator:
    def __init__(self, registry: TenantRegistry, queue: LearningQueue):
        self.registry = registry
        self.queue = queue

    def process(self, batch_size: int = 100) -> int:
        batch = self.queue.drain(batch_size)

        for event in batch:
            tenant = self.registry.get(event.tenant_id)
            tenant.replay.store(event.active_ids)

            for nid in event.active_ids:
                tenant.memory.hold(nid, strength=1.0)

        return len(batch)
