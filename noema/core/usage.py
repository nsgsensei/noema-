from dataclasses import dataclass, field
from typing import Dict


@dataclass
class UsageMeter:
    """Counts service actions per tenant."""

    _counts: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def record(self, tenant_id: str, action: str, amount: int = 1) -> None:
        if not tenant_id:
            raise ValueError("tenant_id must not be empty")
        if amount < 0:
            raise ValueError("amount must not be negative")

        tenant = self._counts.setdefault(tenant_id, {})
        tenant[action] = tenant.get(action, 0) + amount

    def usage(self, tenant_id: str) -> Dict[str, int]:
        return dict(self._counts.get(tenant_id, {}))

    def total(self, tenant_id: str) -> int:
        return sum(self._counts.get(tenant_id, {}).values())

    def reset(self, tenant_id: str) -> None:
        self._counts.pop(tenant_id, None)


    def snapshot(self) -> Dict[str, Dict[str, int]]:
        return {
            tenant_id: dict(counts)
            for tenant_id, counts in self._counts.items()
        }

    def tenants(self):
        return list(self._counts)
