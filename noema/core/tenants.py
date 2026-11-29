import hashlib
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote, unquote

from .shared import SharedBase, TenantOverlay


class TenantQuotaExceeded(Exception):
    """Raised when a tenant tries to learn past its private memory limit."""


class SnapshotMismatch(Exception):
    """Raised when a snapshot was built against a different base."""


@dataclass
class TenantRegistry:
    """Creates, routes to, deletes, and snapshots one overlay per tenant."""

    base: SharedBase
    journal: Optional[object] = None
    max_private_memories: Optional[int] = None
    _overlays: Dict[str, TenantOverlay] = field(default_factory=dict)

    def overlay(self, tenant_id: str) -> TenantOverlay:
        if not tenant_id:
            raise ValueError("tenant_id must not be empty")

        if tenant_id not in self._overlays:
            self._overlays[tenant_id] = self.base.new_overlay()

        return self._overlays[tenant_id]

    def learn(self, tenant_id: str, channels: dict, label: str = "", journal: bool = True) -> int:
        overlay = self.overlay(tenant_id)

        if (
            self.max_private_memories is not None
            and overlay.private_memory_count() >= self.max_private_memories
        ):
            raise TenantQuotaExceeded(
                f"tenant {tenant_id!r} reached its limit of "
                f"{self.max_private_memories} private memories"
            )

        concept_id = overlay.learn(channels, label)
        if journal and self.journal is not None:
            self.journal.append(tenant_id, channels, label)
        return concept_id

    def delete(self, tenant_id: str, journal: bool = True) -> None:
        self._overlays.pop(tenant_id, None)
        if journal and self.journal is not None:
            self.journal.append_delete(tenant_id)

    def export_tenant(self, tenant_id: str, path: str) -> None:
        if tenant_id not in self._overlays:
            raise KeyError(f"unknown tenant: {tenant_id!r}")

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        with target.open("wb") as handle:
            pickle.dump(self._overlays[tenant_id].network, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def import_tenant(self, tenant_id: str, path: str) -> None:
        if not tenant_id:
            raise ValueError("tenant_id must not be empty")

        with Path(path).open("rb") as handle:
            network = pickle.load(handle)

        self._overlays[tenant_id] = TenantOverlay(self.base, network)

    def base_fingerprint(self) -> str:
        keys = sorted(repr(key) for key in self.base.sensor_keys)
        payload = "|".join(keys) + f"|concepts={len(self.base.base_concepts)}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def export_all(self, directory: str) -> List[str]:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        paths = []
        for tenant_id in self._overlays:
            filename = quote(tenant_id, safe="") + ".pkl"
            path = target / filename
            self.export_tenant(tenant_id, str(path))
            paths.append(str(path))

        manifest = {
            "version": 1,
            "base_fingerprint": self.base_fingerprint(),
            "tenants": list(self._overlays),
        }
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return paths

    def import_all(self, directory: str) -> int:
        target = Path(directory)
        if not target.exists():
            return 0

        manifest_path = target / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("version") != 1:
                raise SnapshotMismatch(
                    f"unsupported snapshot version: {manifest.get('version')!r}"
                )
            if manifest.get("base_fingerprint") != self.base_fingerprint():
                raise SnapshotMismatch("snapshot was built against a different base")

        count = 0
        for path in sorted(target.glob("*.pkl")):
            tenant_id = unquote(path.stem)
            self.import_tenant(tenant_id, str(path))
            count += 1
        return count

    def recall_accuracy(self, tenant_id: str) -> float:
        return self.overlay(tenant_id).recall_accuracy()

    def private_memory_count(self, tenant_id: str) -> int:
        return self.overlay(tenant_id).private_memory_count()

    def tenant_ids(self) -> List[str]:
        return list(self._overlays)

    def tenant_count(self) -> int:
        return len(self._overlays)
