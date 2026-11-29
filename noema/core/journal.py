import pickle
from pathlib import Path
from typing import Dict, List, Optional


class TenantJournal:
    """Append-only log of private tenant learning and deletion events."""

    def __init__(self, path: str, cursor_path: Optional[str] = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cursor_path = Path(cursor_path) if cursor_path else Path(str(path) + ".cursor")

    def _write(self, records: List[dict]) -> None:
        with self.path.open("wb") as handle:
            pickle.dump(records, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def append(self, tenant_id: str, channels: Dict[str, object], label: str = "") -> None:
        records = self.records()
        records.append(
            {
                "type": "learn",
                "tenant_id": tenant_id,
                "label": label,
                "channels": channels,
            }
        )
        self._write(records)

    def append_delete(self, tenant_id: str) -> None:
        records = self.records()
        records.append({"type": "delete", "tenant_id": tenant_id})
        self._write(records)

    def records(self) -> List[dict]:
        if not self.path.exists():
            return []

        with self.path.open("rb") as handle:
            return pickle.load(handle)

    def _read_cursor(self) -> int:
        if not self.cursor_path.exists():
            return 0
        try:
            return int(self.cursor_path.read_text().strip())
        except ValueError:
            return 0

    def _write_cursor(self, value: int) -> None:
        self.cursor_path.write_text(str(value))

    def _apply(self, registry, record: dict) -> None:
        if record.get("type") == "delete":
            registry.delete(record["tenant_id"], journal=False)
        else:
            registry.learn(
                record["tenant_id"],
                record["channels"],
                record.get("label", ""),
                journal=False,
            )

    def replay(self, registry) -> int:
        count = 0
        for record in self.records():
            self._apply(registry, record)
            count += 1
        self._write_cursor(len(self.records()))
        return count

    def replay_new(self, registry) -> int:
        records = self.records()
        cursor = self._read_cursor()

        if cursor > len(records):
            cursor = 0

        count = 0
        for record in records[cursor:]:
            self._apply(registry, record)
            count += 1

        self._write_cursor(len(records))
        return count

    def compact(self) -> int:
        records = self.records()

        last_delete = {}
        for i, record in enumerate(records):
            if record.get("type") == "delete":
                last_delete[record["tenant_id"]] = i

        kept = []
        for i, record in enumerate(records):
            tenant_id = record["tenant_id"]
            if record.get("type") == "delete":
                if last_delete.get(tenant_id) == i:
                    kept.append(record)
            else:
                if tenant_id not in last_delete or i > last_delete[tenant_id]:
                    kept.append(record)

        removed = len(records) - len(kept)
        self._write(kept)
        self.clear_cursor()
        return removed

    def clear_cursor(self) -> None:
        if self.cursor_path.exists():
            self.cursor_path.unlink()

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
        self.clear_cursor()
