import os
from dataclasses import dataclass
from typing import Optional


def _bool(value: str, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Config:
    host: str = "127.0.0.1"
    port: int = 8000
    with_auth: bool = True
    with_usage: bool = True
    rate_limit_capacity: Optional[int] = None
    rate_limit_refill: Optional[float] = None
    max_body_bytes: int = 1_048_576

    @classmethod
    def from_env(cls) -> "Config":
        port = int(os.environ.get("NOEMA_PORT", "8000"))
        if port < 0 or port > 65535:
            raise ValueError("NOEMA_PORT must be between 0 and 65535")

        capacity_raw = os.environ.get("NOEMA_RATE_CAPACITY")
        refill_raw = os.environ.get("NOEMA_RATE_REFILL")

        capacity = int(capacity_raw) if capacity_raw else None
        refill = float(refill_raw) if refill_raw else None

        if (capacity is None) != (refill is None):
            raise ValueError("set both NOEMA_RATE_CAPACITY and NOEMA_RATE_REFILL")

        max_body = int(os.environ.get("NOEMA_MAX_BODY", "1048576"))
        if max_body <= 0:
            raise ValueError("NOEMA_MAX_BODY must be positive")

        return cls(
            host=os.environ.get("NOEMA_HOST", "127.0.0.1"),
            port=port,
            with_auth=_bool(os.environ.get("NOEMA_AUTH"), True),
            with_usage=_bool(os.environ.get("NOEMA_USAGE"), True),
            rate_limit_capacity=capacity,
            rate_limit_refill=refill,
            max_body_bytes=max_body,
        )
