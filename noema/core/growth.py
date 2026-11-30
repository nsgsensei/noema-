"""Autonomous growth: choose a topic, learn it durably, and grow the network.

Runs as a nightly pass. Each cycle picks a focus topic from the tenant's
journal, fetches fresh material over the web channel, learns it, and
rehearses the audiovisual network so promotion can happen.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from . import storage
from .nightly import NightlyLoop
from .websearch import WebSearchEncoder
from .network import recall_accuracy


class GrowthLoop:
    def __init__(self, service, nightly: NightlyLoop, encoder: WebSearchEncoder):
        self.service = service
        self.nightly = nightly
        self.encoder = encoder
        self.covered: Dict[str, set] = {}

    def _seen(self, tenant_id: str) -> set:
        if tenant_id not in self.covered:
            seen = set()
            for entry in storage.journal_for(tenant_id):
                label = entry.get("label") or ""
                if label:
                    seen.add(label)
            self.covered[tenant_id] = seen
        return self.covered[tenant_id]

    def _next_topic(self, tenant_id: str) -> Optional[str]:
        """Study the concept the network recalls worst, skipping covered ones."""
        seen = self._seen(tenant_id)

        # Ask the network which stored memories it fails to recall
        network = self.service.registry.overlay(tenant_id).network
        truth = getattr(network, 'truth', [])
        weakest = None
        for idx, (label, audio_key, image_keys) in enumerate(truth):
            if not label or label in seen:
                continue
            score = recall_accuracy(network, indices=[idx])
            if weakest is None or score < weakest[0]:
                weakest = (score, label)

        if weakest is not None:
            return weakest[1]

        # Nothing left in the network; fall back to journal order
        for label in list(seen):
            follow_up = f"{label} explained"
            if follow_up not in seen:
                return follow_up
        return None

    def cycle(self, tenant_id: str, limit: int = 3) -> Dict[str, object]:
        topic = self._next_topic(tenant_id)
        learned = 0
        if topic:
            try:
                self.service.bridge_text(tenant_id, topic, topic, limit=limit)
                self.covered[tenant_id].add(topic)
                learned = 1
            except Exception as exc:
                return {"tenant": tenant_id, "topic": topic, "error": str(exc), "learned": 0}

        report = self.nightly.run_tenant(tenant_id)
        return {
            "tenant": tenant_id,
            "topic": topic,
            "learned": learned,
            "promoted": getattr(report, "promoted", None),
            "passed": getattr(report, "passed", None),
        }

    def run_all(self, tenants: Optional[List[str]] = None) -> List[Dict[str, object]]:
        targets = tenants if tenants is not None else storage.list_tenants()
        return [self.cycle(t) for t in targets]
