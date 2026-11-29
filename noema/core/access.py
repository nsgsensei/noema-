import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional


class AccessLog:
    """Append-only JSONL log of HTTP requests."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        method: str,
        path: str,
        status: int,
        latency_ms: float,
        tenant_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "method": method,
            "path": path,
            "status": status,
            "latency_ms": round(latency_ms, 3),
            "tenant_id": tenant_id,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, separators=(",", ":")) + "\n")

    def entries(self) -> List[dict]:
        if not self.path.exists():
            return []

        out = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
