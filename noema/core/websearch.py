"""Web search as a learning channel.

A query is sent to a search backend, the result snippets are joined into
one document, and that document is encoded with the existing TextEncoder
so it flows through the same learn/replay path as audio and image.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Dict, List, Optional

from .encoders import EncodedSignal
from .text import TextEncoder


class WebSearchClient:
    """Minimal search client. Swappable for a real API by subclassing."""

    def __init__(self, endpoint: str, api_key: str = "", timeout: float = 10.0):
        self.endpoint = endpoint
        self.api_key = api_key
        self.timeout = timeout

    def search(self, query: str, limit: int = 5) -> List[Dict[str, str]]:
        body = json.dumps({"query": query, "max_results": limit}).encode()
        req = urllib.request.Request(self.endpoint, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        results = payload.get("results", [])
        return [
            {"title": r.get("title", ""), "snippet": r.get("content", "")}
            for r in results[:limit]
        ]

    @staticmethod
    def _parse_html(html: str, limit: int) -> List[Dict[str, str]]:
        import re
        out = []
        for m in re.finditer(r'result__a[^>]*>(.*?)</a>.*?result__snippet[^>]*>(.*?)</a>', html, re.S):
            title = re.sub(r"<[^>]+>", "", m.group(1)).strip()
            snippet = re.sub(r"<[^>]+>", "", m.group(2)).strip()
            if title:
                out.append({"title": title, "snippet": snippet})
            if len(out) >= limit:
                break
        return out

    @staticmethod
    def _extract(payload, limit: int) -> List[Dict[str, str]]:
        results = payload
        if isinstance(payload, dict):
            for key in ("web", "results", "organic", "items", "data"):
                node = payload.get(key)
                if isinstance(node, dict):
                    results = node
                    continue
                if isinstance(node, list):
                    results = node
                    break
            if isinstance(results, dict):
                results = results.get("results", results.get("value", []))
        if not isinstance(results, list):
            return []
        out = []
        for r in results[:limit]:
            if not isinstance(r, dict):
                continue
            out.append({
                "title": r.get("title", r.get("name", "")),
                "snippet": r.get("snippet", r.get("description", r.get("content", ""))),
            })
        return out


class WebSearchEncoder:
    """Fetch results for a query and encode them as a single signal."""

    def __init__(self, client: WebSearchClient, text_encoder: Optional[TextEncoder] = None):
        self.client = client
        self.text_encoder = text_encoder or TextEncoder()

    def encode_query(self, query: str, limit: int = 5) -> EncodedSignal:
        results = self.client.search(query, limit=limit)
        return self.encode_results(results)

    def encode_results(self, results: List[Dict[str, str]]) -> EncodedSignal:
        """Encode pre-fetched results. Keeps this testable without a network."""
        document = " ".join(
            f"{r.get('title', '')} {r.get('snippet', '')}".strip() for r in results
        )
        return self.text_encoder.encode(document)
