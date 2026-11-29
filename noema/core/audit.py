import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List


class AuditLog:
    """Append-only JSONL log of tenant operations."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, action: str, tenant_id: str, detail: str = "") -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "tenant_id": tenant_id,
            "detail": detail,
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

    def clear_tenant(self, tenant_id: str) -> int:
        entries = self.entries()
        kept = [e for e in entries if e.get("tenant_id") != tenant_id]
        removed = len(entries) - len(kept)
        with self.path.open("w", encoding="utf-8") as handle:
            for entry in kept:
                handle.write(json.dumps(entry, separators=(",", ":")) + "\n")
        return removed

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
