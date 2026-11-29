import time
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class _Bucket:
    tokens: float
    last: float


@dataclass
class TenantRateLimiter:
    """A token bucket per tenant."""

    capacity: int
    refill_per_second: float
    _buckets: Dict[str, _Bucket] = field(default_factory=dict)

    def __post_init__(self):
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")
        if self.refill_per_second <= 0:
            raise ValueError("refill_per_second must be positive")

    def allow(self, tenant_id: str, now: Optional[float] = None) -> bool:
        if not tenant_id:
            raise ValueError("tenant_id must not be empty")

        current = time.monotonic() if now is None else now
        bucket = self._buckets.get(tenant_id)

        if bucket is None:
            bucket = _Bucket(tokens=float(self.capacity), last=current)
            self._buckets[tenant_id] = bucket

        elapsed = max(0.0, current - bucket.last)
        bucket.tokens = min(
            float(self.capacity),
            bucket.tokens + elapsed * self.refill_per_second,
        )
        bucket.last = current

        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return True
        return False

    def remaining(self, tenant_id: str, now: Optional[float] = None) -> float:
        bucket = self._buckets.get(tenant_id)
        if bucket is None:
            return float(self.capacity)

        current = time.monotonic() if now is None else now
        elapsed = max(0.0, current - bucket.last)
        return min(
            float(self.capacity),
            bucket.tokens + elapsed * self.refill_per_second,
        )

    def reset(self, tenant_id: str) -> None:
        self._buckets.pop(tenant_id, None)
