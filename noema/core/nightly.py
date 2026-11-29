import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

from .encoders import EncodedSignal
from .maintenance import Maintenance
from .network import (
    TenantNetwork,
    build_network,
    learn_experience,
    recall_accuracy,
)
from .promotion import PromotionResult, ShadowPromotion
from .replay import Consolidator, ReplayBuffer, concept_patterns
from .scorecard import Scorecard
from .sleep import SleepCycle

ALLOWED_BANDS = {
    "audio": {"audio"},
    "image": {"lum", "rg", "by"},
}


@dataclass
class ExperienceEvent:
    tenant_id: str
    channels: Dict[str, EncodedSignal]
    label: str = ""
    timestamp: int = 0


def validate_event(event: ExperienceEvent, max_bands: int = 4096) -> Optional[str]:
    """Return None if the event is acceptable, otherwise the reason it is not."""
    if not isinstance(event.tenant_id, str) or not event.tenant_id:
        return "missing tenant id"

    if not isinstance(event.channels, dict):
        return "channels must be a dict"

    if set(event.channels) != set(ALLOWED_BANDS):
        return "channels must be exactly audio and image"

    total = 0

    for name, signal in event.channels.items():
        bands = getattr(signal, "bands", None)

        if not isinstance(bands, dict) or not bands:
            return f"{name} has no bands"

        total += len(bands)

        for key, value in bands.items():
            if not (isinstance(key, tuple) and len(key) == 3):
                return f"{name} has a malformed band key"

            if key[0] not in ALLOWED_BANDS[name]:
                return f"{name} contains a band that belongs elsewhere"

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return f"{name} has a non-numeric band value"

            if not math.isfinite(value) or value < 0:
                return f"{name} has an invalid band value"

        if sum(bands.values()) <= 0:
            return f"{name} carries no energy"

    if total > max_bands:
        return "too many bands"

    return None


class EventQueue:
    """Per-tenant backlog with backpressure."""

    def __init__(self, max_per_tenant: int = 100):
        self.max_per_tenant = max_per_tenant
        self._queues: Dict[str, Deque[ExperienceEvent]] = {}

    def put(self, event: ExperienceEvent) -> None:
        queue = self._queues.setdefault(event.tenant_id, deque())

        if len(queue) >= self.max_per_tenant:
            raise OverflowError(f"backlog full for tenant: {event.tenant_id}")

        queue.append(event)

    def drain(self, tenant_id: str, limit: Optional[int] = None) -> List[ExperienceEvent]:
        queue = self._queues.get(tenant_id)

        if not queue:
            return []

        count = len(queue) if limit is None else min(limit, len(queue))
        return [queue.popleft() for _ in range(count)]

    def pending(self, tenant_id: str) -> int:
        return len(self._queues.get(tenant_id, ()))

    def tenants(self) -> List[str]:
        return [tenant for tenant, queue in self._queues.items() if queue]


@dataclass
class NightReport:
    tenant_id: str
    received: int = 0
    accepted: int = 0
    rejected: List[Tuple[str, str]] = field(default_factory=list)
    quarantined: int = 0
    reasons: List[str] = field(default_factory=list)
    event_reasons: List[Tuple[str, List[str]]] = field(default_factory=list)


def make_scorecard(network: TenantNetwork) -> Scorecard:
    card = Scorecard()

    card.register(
        "established_memories",
        lambda: recall_accuracy(network, range(0, network.new_from)),
        threshold=1.0,
    )
    card.register(
        "new_memories",
        lambda: recall_accuracy(
            network, range(network.new_from, len(network.truth))
        ),
        threshold=1.0,
    )

    return card


class NightlyLoop:
    """Each night: validate a tenant's events, learn and sleep in a shadow
    copy of that tenant's network, and promote it only if the scorecard
    allows. Tenants never share a network.
    """

    def __init__(
        self,
        queue: EventQueue,
        factory: Callable[[], TenantNetwork] = build_network,
        sleep_cycles: int = 3,
        isolate_failures: bool = True,
    ):
        self.queue = queue
        self.factory = factory
        self.sleep_cycles = sleep_cycles
        self.isolate_failures = isolate_failures

        self.networks: Dict[str, TenantNetwork] = {}
        self.quarantine: Dict[str, List[Tuple[ExperienceEvent, List[str]]]] = {}

    def network_for(self, tenant_id: str) -> TenantNetwork:
        if tenant_id not in self.networks:
            network = self.factory()
            network.new_from = len(network.truth)
            self.networks[tenant_id] = network

        return self.networks[tenant_id]

    def _training(self, events: List[ExperienceEvent]):
        def train(shadow: TenantNetwork) -> None:
            shadow.new_from = len(shadow.truth)

            for event in events:
                learn_experience(shadow, event.channels, event.label)

            neurons = shadow.runtime.neurons
            shadow.binder.concepts = [
                c for c in shadow.binder.concepts if neurons.contains(c)
            ]

            buffer = ReplayBuffer()
            for pattern in concept_patterns(
                shadow.runtime.synapses, shadow.binder.concepts
            ):
                buffer.store(pattern)

            SleepCycle(
                shadow.runtime,
                buffer,
                Consolidator(shadow.runtime, buffer),
                maintenance=Maintenance(shadow.runtime),
            ).run(self.sleep_cycles)

            shadow.binder.concepts = [
                c for c in shadow.binder.concepts if neurons.contains(c)
            ]

        return train

    def _attempt(self, tenant_id: str, events: List[ExperienceEvent]) -> PromotionResult:
        live = self.networks[tenant_id]
        live.new_from = len(live.truth)

        result = ShadowPromotion(
            self._training(events),
            make_scorecard,
            regression_checks=["established_memories"],
        ).run(live)

        if result.promoted:
            result.system.new_from = len(result.system.truth)
            self.networks[tenant_id] = result.system

        return result

    def _hold(self, tenant_id: str, event: ExperienceEvent, reasons: List[str]) -> None:
        self.quarantine.setdefault(tenant_id, []).append((event, list(reasons)))

    def run_tenant(self, tenant_id: str, limit: Optional[int] = None) -> NightReport:
        self.network_for(tenant_id)

        events = self.queue.drain(tenant_id, limit)
        report = NightReport(tenant_id=tenant_id, received=len(events))

        valid: List[ExperienceEvent] = []

        for event in events:
            reason = validate_event(event)

            if reason is None:
                valid.append(event)
            else:
                report.rejected.append((event.label, reason))

        if not valid:
            return report

        result = self._attempt(tenant_id, valid)

        if result.promoted:
            report.accepted = len(valid)
            return report

        report.reasons = list(result.reasons)

        if self.isolate_failures and len(valid) > 1:
            for event in valid:
                single = self._attempt(tenant_id, [event])

                if single.promoted:
                    report.accepted += 1
                else:
                    report.quarantined += 1
                    report.event_reasons.append((event.label, list(single.reasons)))
                    self._hold(tenant_id, event, single.reasons)
        else:
            for event in valid:
                report.quarantined += 1
                self._hold(tenant_id, event, result.reasons)

        return report

    def run_all(self) -> Dict[str, NightReport]:
        return {
            tenant_id: self.run_tenant(tenant_id)
            for tenant_id in self.queue.tenants()
        }
