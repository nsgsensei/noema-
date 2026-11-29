import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from urllib.parse import unquote

from .auth import TenantAuth
from .encoders import AudioEncoder, ImageEncoder
from .service import TenantService


@dataclass
class TenantAPI:
    """Maps simple JSON requests onto the tenant service."""

    service: TenantService
    auth: Optional[TenantAuth] = None
    audio_encoder: Optional[AudioEncoder] = None
    image_encoder: Optional[ImageEncoder] = None

    def _openapi(self) -> dict:
        return {
            "openapi": "3.0.0",
            "info": {"title": "Noema API", "version": "0.1.0"},
            "paths": {
                "/health": {"get": {"summary": "Health check"}},
                "/ready": {"get": {"summary": "Readiness check"}},
                "/tenants": {
                    "get": {"summary": "List tenants"},
                    "post": {"summary": "Create a tenant"},
                },
                "/tenants/{tenant_id}": {
                    "get": {"summary": "Get tenant details"},
                    "delete": {"summary": "Delete a tenant"},
                },
                "/tenants/{tenant_id}/stats": {"get": {"summary": "Get tenant statistics"}},
                "/tenants/{tenant_id}/usage": {
                    "get": {"summary": "Get tenant usage"},
                    "delete": {"summary": "Reset tenant usage"},
                },
                "/tenants/{tenant_id}/export": {"get": {"summary": "Export tenant data"}},
                "/tenants/{tenant_id}/memories": {
                    "get": {"summary": "List tenant memories"},
                    "delete": {"summary": "Delete all tenant memories"},
                },
                "/tenants/{tenant_id}/quota": {"get": {"summary": "Get tenant quota"}},
                "/tenants/{tenant_id}/audit": {
                    "get": {"summary": "Get tenant audit entries"},
                    "delete": {"summary": "Clear tenant audit entries"},
                },
                "/tenants/{tenant_id}/audit/search": {"post": {"summary": "Filter tenant audit entries"}},
                "/tenants/{tenant_id}/memory_stats": {"get": {"summary": "Get memory statistics"}},
                "/tenants/{tenant_id}/memories/{index}": {"delete": {"summary": "Delete a private memory"}},
                "/tenants/{tenant_id}/memories/{index}/label": {"post": {"summary": "Relabel a private memory"}},
                "/tenants/{tenant_id}/memories/forget_batch": {"post": {"summary": "Delete several private memories"}},
                "/tenants/{tenant_id}/memories/search": {"post": {"summary": "Search private memories by label"}},
                "/tenants/{tenant_id}/memories/page": {"post": {"summary": "Paginate private memories"}},
                "/tenants/{tenant_id}/memories/import": {"post": {"summary": "Import private memories"}},
                "/tenants/{tenant_id}/memories/forget_label": {"post": {"summary": "Delete memories by label"}},
                "/tenants/{tenant_id}/memories/relabel_label": {"post": {"summary": "Relabel memories by label"}},
                "/tenants/{tenant_id}/learn": {"post": {"summary": "Learn a memory"}},
                "/tenants/{tenant_id}/learn_batch": {"post": {"summary": "Learn several memories"}},
                "/tenants/{tenant_id}/recall": {"post": {"summary": "Measure recall accuracy"}},
            },
        }

    def _authorize(self, tenant_id: str, token: Optional[str]) -> Optional[Tuple[int, Dict[str, object]]]:
        if self.auth is None:
            return None
        if not token:
            return 401, {"error": "missing bearer token"}
        owner = self.auth.verify(token)
        if owner is None:
            return 401, {"error": "invalid or revoked token"}
        if owner != tenant_id:
            return 403, {"error": "token does not belong to this tenant"}
        return None

    def handle(
        self,
        method: str,
        path: str,
        body: Optional[dict] = None,
        token: Optional[str] = None,
    ) -> Tuple[int, Dict[str, object]]:
        method = method.upper()
        path = path.rstrip("/") or "/"

        if method == "GET" and path == "/health":
            return 200, {
                "status": "ok",
                "audit": self.service.audit is not None,
            }

        if method == "POST" and path.startswith("/tenants/") and path.endswith("/memories/relabel_label"):
            tenant_id = unquote(path[len("/tenants/"):-len("/memories/relabel_label")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied

            old_label = body.get("from")
            new_label = body.get("to")
            if not isinstance(old_label, str) or not old_label:
                return 400, {"error": "from label is required"}
            if not isinstance(new_label, str) or not new_label:
                return 400, {"error": "to label is required"}
            if len(new_label) > 100:
                return 400, {"error": "label must be 100 characters or fewer"}

            updated = self.service.relabel_by_label(tenant_id, old_label, new_label)
            return 200, {
                "tenant_id": tenant_id,
                "from": old_label,
                "to": new_label,
                "updated": updated,
            }

        if method == "POST" and path.startswith("/tenants/") and path.endswith("/memories/forget_label"):
            tenant_id = unquote(path[len("/tenants/"):-len("/memories/forget_label")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied

            label = body.get("label")
            if not isinstance(label, str) or not label:
                return 400, {"error": "label is required"}

            deleted = self.service.forget_by_label(tenant_id, label)
            return 200, {
                "tenant_id": tenant_id,
                "label": label,
                "deleted": deleted,
            }

        if method == "POST" and path.startswith("/tenants/") and path.endswith("/memories/import"):
            tenant_id = unquote(path[len("/tenants/"):-len("/memories/import")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied

            items = body.get("memories")
            if not isinstance(items, list) or not items:
                return 400, {"error": "memories must be a non-empty list"}

            for item in items:
                if not isinstance(item, dict):
                    return 400, {"error": "each memory must be an object"}
                if "audio_freq" not in item and "audio" not in item:
                    return 400, {"error": "each memory needs audio_freq or audio"}
                if "image" not in item:
                    return 400, {"error": "each memory needs image"}
                if len(str(item.get("label", ""))) > 100:
                    return 400, {"error": "label must be 100 characters or fewer"}

            if self.audio_encoder is None or self.image_encoder is None:
                return 503, {"error": "encoders are not configured"}

            imported = []
            for item in items:
                try:
                    if "audio" in item:
                        audio = self.audio_encoder.encode(item["audio"])
                    else:
                        freq = float(item["audio_freq"])
                        sample_rate = 16000
                        samples = [
                            math.sin(2 * math.pi * freq * i / sample_rate)
                            for i in range(int(sample_rate * 0.1))
                        ]
                        audio = self.audio_encoder.encode(samples)
                    image = self.image_encoder.encode(item["image"])
                except (KeyError, TypeError, ValueError) as exc:
                    return 400, {"error": f"invalid payload: {exc}"}

                concept_id = self.service.learn(
                    tenant_id,
                    {"audio": audio, "image": image},
                    str(item.get("label", "")),
                )
                imported.append(concept_id)

            return 201, {
                "tenant_id": tenant_id,
                "imported": len(imported),
                "indices": imported,
            }

        if method == "POST" and path.startswith("/tenants/") and path.endswith("/memories/page"):
            tenant_id = unquote(path[len("/tenants/"):-len("/memories/page")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied

            try:
                limit = int(body.get("limit", 20))
                offset = int(body.get("offset", 0))
            except (TypeError, ValueError):
                return 400, {"error": "limit and offset must be integers"}

            if limit < 1 or limit > 100:
                return 400, {"error": "limit must be between 1 and 100"}
            if offset < 0:
                return 400, {"error": "offset must be zero or greater"}

            page = self.service.memories_page(tenant_id, limit, offset)
            return 200, {
                "tenant_id": tenant_id,
                "total": page["total"],
                "limit": page["limit"],
                "offset": page["offset"],
                "memories": page["memories"],
            }

        if method == "POST" and path.startswith("/tenants/") and path.endswith("/memories/search"):
            tenant_id = unquote(path[len("/tenants/"):-len("/memories/search")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            query = str(body.get("label", ""))
            return 200, {
                "tenant_id": tenant_id,
                "memories": self.service.search_memories(tenant_id, query),
            }

        if method == "POST" and path.startswith("/tenants/") and path.endswith("/memories/forget_batch"):
            tenant_id = unquote(path[len("/tenants/"):-len("/memories/forget_batch")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            indices = body.get("indices")
            if not isinstance(indices, list) or not indices:
                return 400, {"error": "indices must be a non-empty list"}

            try:
                unique = sorted({int(index) for index in indices}, reverse=True)
            except (TypeError, ValueError):
                return 400, {"error": "indices must be integers"}
            for index in unique:
                try:
                    self.service.forget_memory(tenant_id, index)
                except ValueError as exc:
                    return 400, {"error": str(exc)}
            return 200, {"tenant_id": tenant_id, "deleted": len(unique)}

        if method == "POST" and path.startswith("/tenants/") and "/memories/" in path and path.endswith("/label"):
            prefix, _, rest = path.partition("/memories/")
            tenant_id = unquote(prefix[len("/tenants/"):])
            index_text, _, _ = rest.partition("/label")
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            try:
                index = int(index_text)
            except ValueError:
                return 400, {"error": "memory index must be an integer"}
            label = str(body.get("label", ""))
            try:
                self.service.relabel_memory(tenant_id, index, label)
            except ValueError as exc:
                return 400, {"error": str(exc)}
            return 200, {"tenant_id": tenant_id, "index": index, "label": label}

        if method == "DELETE" and path.startswith("/tenants/") and "/memories/" in path:
            prefix, _, index_text = path.partition("/memories/")
            tenant_id = unquote(prefix[len("/tenants/"):])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            try:
                index = int(index_text)
            except ValueError:
                return 400, {"error": "memory index must be an integer"}
            try:
                self.service.forget_memory(tenant_id, index)
            except ValueError as exc:
                return 400, {"error": str(exc)}
            return 200, {"tenant_id": tenant_id, "deleted": index}

        if method == "GET" and path.startswith("/tenants/") and path.endswith("/memory_stats"):
            tenant_id = unquote(path[len("/tenants/"):-len("/memory_stats")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            stats = self.service.memory_stats(tenant_id)
            return 200, {
                "tenant_id": tenant_id,
                "base": stats["base"],
                "private": stats["private"],
                "total": stats["total"],
                "labels": stats["labels"],
            }

        if method == "POST" and path.startswith("/tenants/") and path.endswith("/audit/search"):
            tenant_id = unquote(path[len("/tenants/"):-len("/audit/search")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied

            action = body.get("action", "")
            if not isinstance(action, str):
                return 400, {"error": "action must be a string"}
            try:
                limit = int(body.get("limit", 50))
            except (TypeError, ValueError):
                return 400, {"error": "limit must be an integer"}
            if limit < 1 or limit > 500:
                return 400, {"error": "limit must be between 1 and 500"}

            return 200, {
                "tenant_id": tenant_id,
                "entries": self.service.audit_entries(tenant_id, limit, action),
            }

        if method == "DELETE" and path.startswith("/tenants/") and path.endswith("/audit"):
            tenant_id = unquote(path[len("/tenants/"):-len("/audit")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            removed = self.service.clear_audit(tenant_id)
            return 200, {"tenant_id": tenant_id, "removed": removed}

        if method == "GET" and path.startswith("/tenants/") and path.endswith("/audit"):
            tenant_id = unquote(path[len("/tenants/"):-len("/audit")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            return 200, {
                "tenant_id": tenant_id,
                "entries": self.service.audit_entries(tenant_id),
            }

        if method == "GET" and path.startswith("/tenants/") and path.endswith("/quota"):
            tenant_id = unquote(path[len("/tenants/"):-len("/quota")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            quota = self.service.quota(tenant_id)
            return 200, {
                "tenant_id": tenant_id,
                "used": quota["used"],
                "limit": quota["limit"],
                "remaining": quota["remaining"],
            }

        if method == "DELETE" and path.startswith("/tenants/") and path.endswith("/memories"):
            tenant_id = unquote(path[len("/tenants/"):-len("/memories")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            deleted = self.service.forget_all_memories(tenant_id)
            return 200, {"tenant_id": tenant_id, "deleted": deleted}

        if method == "GET" and path.startswith("/tenants/") and path.endswith("/memories"):
            tenant_id = unquote(path[len("/tenants/"):-len("/memories")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            return 200, {
                "tenant_id": tenant_id,
                "memories": self.service.memories(tenant_id),
            }

        if method == "DELETE" and path.startswith("/tenants/") and path.endswith("/usage"):
            tenant_id = unquote(path[len("/tenants/"):-len("/usage")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            if self.service.usage is None:
                return 503, {"error": "usage tracking is disabled"}
            self.service.usage.reset(tenant_id)
            return 200, {
                "tenant_id": tenant_id,
                "usage": self.service.usage.usage(tenant_id),
            }

        if method == "GET" and path.startswith("/tenants/") and path.endswith("/export"):
            tenant_id = unquote(path[len("/tenants/"):-len("/export")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            return 200, {
                "tenant_id": tenant_id,
                "stats": self.service.stats(tenant_id),
                "usage": self.service.usage.usage(tenant_id),
            }

        if method == "POST" and path.startswith("/tenants/") and path.endswith("/learn_batch"):
            tenant_id = unquote(path[len("/tenants/"):-len("/learn_batch")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            if self.audio_encoder is None or self.image_encoder is None:
                return 503, {"error": "encoders are not configured"}
            items = body.get("memories")
            if not isinstance(items, list) or not items:
                return 400, {"error": "memories must be a non-empty list"}

            concept_ids = []
            for item in items:
                try:
                    if "audio" in item:
                        audio = self.audio_encoder.encode(item["audio"])
                    else:
                        freq = float(item["audio_freq"])
                        sample_rate = 16000
                        samples = [
                            math.sin(2 * math.pi * freq * i / sample_rate)
                            for i in range(int(sample_rate * 0.1))
                        ]
                        audio = self.audio_encoder.encode(samples)
                    image = self.image_encoder.encode(item["image"])
                except (KeyError, TypeError, ValueError) as exc:
                    return 400, {"error": f"invalid payload: {exc}"}
                concept_ids.append(
                    self.service.learn(
                        tenant_id,
                        {"audio": audio, "image": image},
                        str(item.get("label", "")),
                    )
                )
            return 201, {"tenant_id": tenant_id, "concept_ids": concept_ids}

        if method == "POST" and path.startswith("/tenants/") and path.endswith("/learn"):
            tenant_id = unquote(path[len("/tenants/"):-len("/learn")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            if self.audio_encoder is None or self.image_encoder is None:
                return 503, {"error": "encoders are not configured"}
            if not body:
                return 400, {"error": "body is required"}

            try:
                if "audio" in body:
                    audio = self.audio_encoder.encode(body["audio"])
                else:
                    freq = float(body["audio_freq"])
                    sample_rate = 16000
                    samples = [
                        math.sin(2 * math.pi * freq * i / sample_rate)
                        for i in range(int(sample_rate * 0.1))
                    ]
                    audio = self.audio_encoder.encode(samples)
                image = self.image_encoder.encode(body["image"])
            except (KeyError, TypeError, ValueError) as exc:
                return 400, {"error": f"invalid payload: {exc}"}

            concept_id = self.service.learn(
                tenant_id,
                {"audio": audio, "image": image},
                str(body.get("label", "")),
            )
            return 201, {"tenant_id": tenant_id, "concept_id": concept_id}

        if method == "POST" and path.startswith("/tenants/") and path.endswith("/recall"):
            tenant_id = unquote(path[len("/tenants/"):-len("/recall")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            return 200, {
                "tenant_id": tenant_id,
                "recall_accuracy": self.service.recall(tenant_id),
            }

        if method == "GET" and path == "/openapi.json":
            return 200, self._openapi()

        if method == "GET" and path == "/ready":
            checks = {
                "base": self.service.registry.base is not None,
                "registry": self.service.registry is not None,
            }
            if all(checks.values()):
                return 200, {"status": "ready", "checks": checks}
            return 503, {"status": "not ready", "checks": checks}

        if method == "POST" and path == "/auth/rotate":
            if self.auth is None:
                return 503, {"error": "authentication is not configured"}
            if not token:
                return 401, {"error": "missing bearer token"}
            new_token = self.auth.rotate(token)
            if new_token is None:
                return 401, {"error": "invalid or revoked token"}
            return 200, {"token": new_token}

        if method == "GET" and path == "/metrics":
            return 200, self.service.metrics()

        if method == "GET" and path == "/tenants":
            return 200, {"tenants": self.service.tenants()}

        if method == "GET" and path == "/usage":
            usage = self.service.usage
            return 200, {"usage": usage.snapshot() if usage is not None else {}}

        if method == "GET" and path.startswith("/tenants/") and path.endswith("/stats"):
            tenant_id = unquote(path[len("/tenants/"):-len("/stats")])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            return 200, self.service.stats(tenant_id)

        if method == "DELETE" and path.startswith("/tenants/"):
            tenant_id = unquote(path[len("/tenants/"):])
            if not tenant_id:
                return 400, {"error": "tenant id is required"}
            denied = self._authorize(tenant_id, token)
            if denied is not None:
                return denied
            self.service.forget(tenant_id)
            return 200, {"deleted": tenant_id}

        if method == "POST" and path == "/tenants":
            if not body or not body.get("tenant_id"):
                return 400, {"error": "tenant_id is required"}

            tenant_id = str(body["tenant_id"])
            if tenant_id in self.service.tenants():
                return 409, {"error": "tenant already exists"}

            self.service.registry.overlay(tenant_id)
            token = None
            if self.auth is not None:
                token = self.auth.issue(tenant_id)

            return 201, {"tenant_id": tenant_id, "token": token}

        return 404, {"error": "not found"}
