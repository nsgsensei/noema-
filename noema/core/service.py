from dataclasses import dataclass

from . import storage
from typing import Dict, List, Optional

from .audit import AuditLog
from .auth import TenantAuth
from .ratelimit import TenantRateLimiter
from .tenants import TenantRegistry
from .usage import UsageMeter


class RateLimitExceeded(Exception):
    """Raised when a tenant has spent its request budget."""


@dataclass
class TenantService:
    """A thin facade over the tenant registry for application callers."""

    registry: TenantRegistry
    audit: Optional[AuditLog] = None
    auth: Optional[TenantAuth] = None
    limiter: Optional[TenantRateLimiter] = None
    usage: Optional[UsageMeter] = None

    def _record(self, action: str, tenant_id: str, detail: str = "") -> None:
        if self.audit is not None:
            self.audit.record(action, tenant_id, detail)
        if self.usage is not None:
            self.usage.record(tenant_id, action)

    def _tenant_for(self, token: str) -> str:
        if self.auth is None:
            raise RuntimeError("authentication is not configured")

        tenant_id = self.auth.verify(token)
        if tenant_id is None:
            raise PermissionError("invalid or revoked token")
        return tenant_id

    def _check_rate(self, tenant_id: str) -> None:
        if self.limiter is None:
            return
        if not self.limiter.allow(tenant_id):
            self._record("rate_limited", tenant_id)
            raise RateLimitExceeded(f"tenant {tenant_id!r} is rate limited")

    def relabel_memory(self, tenant_id: str, index: int, label: str) -> None:
        self.registry.overlay(tenant_id).relabel(index, label)
        self._record("relabel_memory", tenant_id, f"{index}:{label}")

    def search_memories(self, tenant_id: str, query: str) -> list:
        needle = query.lower()
        return [
            item
            for item in self.memories(tenant_id)
            if needle in str(item.get("label", "")).lower()
        ]

    def forget_memory(self, tenant_id: str, index: int) -> None:
        self.registry.overlay(tenant_id).forget(index)
        self._record("forget_memory", tenant_id, str(index))

    def relabel_by_label(self, tenant_id: str, old_label: str, new_label: str) -> int:
        overlay = self.registry.overlay(tenant_id)
        matches = [
            item
            for item in overlay.private_memories()
            if str(item.get("label", "")) == old_label
        ]
        for item in matches:
            overlay.relabel(item["index"], new_label)
            self._record(
                "relabel_memory",
                tenant_id,
                f"{item['index']}:{new_label}",
            )
        return len(matches)

    def forget_by_label(self, tenant_id: str, label: str) -> int:
        overlay = self.registry.overlay(tenant_id)
        matches = [
            item
            for item in overlay.private_memories()
            if str(item.get("label", "")) == label
        ]
        deleted = 0
        for item in sorted(matches, key=lambda entry: entry["index"], reverse=True):
            self.forget_memory(tenant_id, item["index"])
            deleted += 1
        return deleted

    def forget_all_memories(self, tenant_id: str) -> int:
        overlay = self.registry.overlay(tenant_id)
        deleted = 0
        while True:
            private = overlay.private_memories()
            if not private:
                break
            self.forget_memory(tenant_id, private[-1]["index"])
            deleted += 1
        return deleted

    def memories_page(self, tenant_id: str, limit: int, offset: int) -> dict:
        items = self.memories(tenant_id)
        total = len(items)
        start = max(0, offset)
        end = start + max(0, limit)
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "memories": items[start:end],
        }

    def memory_stats(self, tenant_id: str) -> dict:
        overlay = self.registry.overlay(tenant_id)
        private = overlay.private_memories()
        labels = {}
        for item in private:
            label = str(item.get("label", ""))
            labels[label] = labels.get(label, 0) + 1
        base = overlay.base_memory_count()
        private_count = overlay.private_memory_count()
        return {
            "base": base,
            "private": private_count,
            "total": base + private_count,
            "labels": labels,
        }

    def clear_audit(self, tenant_id: str) -> int:
        if self.audit is None:
            return 0
        return self.audit.clear_tenant(tenant_id)

    def audit_entries(self, tenant_id: str, limit: int = 50, action: str = "") -> list:
        if self.audit is None:
            return []
        mine = [e for e in self.audit.entries() if e.get("tenant_id") == tenant_id]
        if action:
            mine = [e for e in mine if e.get("action") == action]
        return mine[-limit:]

    def quota(self, tenant_id: str) -> dict:
        overlay = self.registry.overlay(tenant_id)
        used = overlay.private_memory_count()
        limit = self.registry.max_private_memories
        remaining = None if limit is None else max(0, limit - used)
        return {
            "used": used,
            "limit": limit,
            "remaining": remaining,
        }

    def memories(self, tenant_id: str) -> list:
        return self.registry.overlay(tenant_id).private_memories()

    def learn(self, tenant_id: str, channels: dict, label: str = "") -> int:
        self._check_rate(tenant_id)
        concept_id = self.registry.learn(tenant_id, channels, label)
        self._record("learn", tenant_id, label)
        storage.ensure_tenant(tenant_id)
        storage.append_journal(tenant_id, channels, label)
        return concept_id

    def bridge_text(self, tenant_id: str, label: str, query: str, limit: int = 5) -> int:
        """Study a concept via search and reinforce it in the network.

        The search result is encoded as text, then re-learned against the
        concept's existing audio cue so recall for that concept can improve.
        """
        from .websearch import WebSearchEncoder

        self._check_rate(tenant_id)
        encoder = getattr(self, '_web_encoder', None)
        if encoder is None:
            raise RuntimeError('no web search encoder configured')

        network = self.registry.overlay(tenant_id).network
        truth = getattr(network, 'truth', [])
        entry = next((e for e in truth if e[0] == label), None)
        if entry is None:
            concept_id = self.web_search(tenant_id, query, limit=limit)
            return concept_id

        _, audio_key, image_keys = entry
        text_sig = encoder.encode_query(query, limit=limit)

        # Build a signal carrying the concept's original audio and the new text bands
        audio_enc = getattr(self, '_audio_encoder', None)
        if audio_enc is None:
            raise RuntimeError('no audio encoder configured to rebuild the cue')

        import numpy as np
        cue = self._audio_cue(audio_key, audio_enc)

        # Rebuild the image target from the concept's stored keys
        from .encoders import EncodedSignal
        rebuilt_image = EncodedSignal(
            bands={k: 1.0 for k in image_keys},
            sample_rate=None,
        )
        channels = {'audio': cue, 'image': rebuilt_image, 'text': text_sig}

        concept_id = self.learn(tenant_id, channels, label)
        self._record('bridge', tenant_id, label)
        return concept_id

    def _audio_cue(self, audio_key, audio_enc):
        """Reconstruct an audio signal whose top band matches the stored key."""
        import numpy as np

        kind, band, channel = audio_key if len(audio_key) == 3 else ('audio', 0, 0)
        freqs = np.fft.rfftfreq(2048, 1.0 / getattr(audio_enc, 'sample_rate', 48000))
        idx = min(len(freqs) - 1, max(0, band))
        target = float(freqs[idx])
        t = np.arange(2048) / float(getattr(audio_enc, 'sample_rate', 48000))
        tone = np.sin(2 * np.pi * target * t).astype(np.float32)
        return audio_enc.encode(tone)

    def web_search(self, tenant_id: str, query: str, limit: int = 5) -> int:
        """Fetch results and store them as a journaled text memory.

        Text does not fit the audio-cue/image-target network, so it is kept
        in the durable journal as its own channel instead of being forced
        through learn_experience.
        """
        import json
        from . import storage as _storage
        from .websearch import WebSearchEncoder

        self._check_rate(tenant_id)
        encoder = getattr(self, "_web_encoder", None)
        if encoder is None:
            raise RuntimeError("no web search encoder configured")

        sig = encoder.encode_query(query, limit=limit)
        _storage.ensure_tenant(tenant_id)
        _storage.append_journal(
            tenant_id,
            {"text": {"bands": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sig.bands.items()},
                       "sample_rate": sig.sample_rate}},
            query,
        )
        self._record("web_search", tenant_id, query)
        return len(sig.bands)

    def recall(self, tenant_id: str) -> float:
        self._check_rate(tenant_id)
        score = self.registry.recall_accuracy(tenant_id)
        self._record("recall", tenant_id, f"{score:.4f}")
        return score

    def forget(self, tenant_id: str) -> None:
        self.registry.delete(tenant_id)
        if self.auth is not None:
            self.auth.revoke_tenant(tenant_id)
        self._record("forget", tenant_id)

    def stats(self, tenant_id: str) -> Dict[str, object]:
        overlay = self.registry.overlay(tenant_id)
        result = {
            "tenant_id": tenant_id,
            "base_memories": overlay.base_memory_count(),
            "private_memories": overlay.private_memory_count(),
            "recall_accuracy": overlay.recall_accuracy(),
        }
        self._record("stats", tenant_id)
        return result

    def export_tenant(self, tenant_id: str, path: str) -> None:
        self.registry.export_tenant(tenant_id, path)
        self._record("export", tenant_id, path)

    def import_tenant(self, tenant_id: str, path: str) -> None:
        self.registry.import_tenant(tenant_id, path)
        self._record("import", tenant_id, path)

    def backup(self, directory: str) -> List[str]:
        paths = self.registry.export_all(directory)
        self._record("backup", "*", directory)
        return paths

    def restore(self, directory: str) -> int:
        count = self.registry.import_all(directory)
        self._record("restore", "*", directory)
        return count

    def tenants(self) -> List[str]:
        return self.registry.tenant_ids()


    def metrics(self) -> Dict[str, object]:
        tenants = self.registry.tenant_ids()
        total_private = sum(
            self.registry.private_memory_count(tenant_id)
            for tenant_id in tenants
        )
        base_memories = 0
        if tenants:
            base_memories = self.registry.overlay(tenants[0]).base_memory_count()

        return {
            "tenant_count": len(tenants),
            "total_private_memories": total_private,
            "base_memories": base_memories,
            "usage": self.usage.snapshot() if self.usage is not None else {},
        }

    def learn_as(self, token: str, channels: dict, label: str = "") -> int:
        return self.learn(self._tenant_for(token), channels, label)

    def recall_as(self, token: str) -> float:
        return self.recall(self._tenant_for(token))

    def forget_as(self, token: str) -> None:
        self.forget(self._tenant_for(token))

    def stats_as(self, token: str) -> Dict[str, object]:
        return self.stats(self._tenant_for(token))
