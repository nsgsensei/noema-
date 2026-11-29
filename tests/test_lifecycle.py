import tempfile
from pathlib import Path

from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_full_tenant_lifecycle():
    path = str(Path(tempfile.mkdtemp()) / "audit.jsonl")
    api = create_app(audit_path=path)
    token = api.auth.issue("alice")

    def call(method, route, body=None):
        return api.handle(method, f"/tenants/alice{route}", body or {}, token=token)

    status, body = call("POST", "/memories/import", {
        "memories": [
            {"audio_freq": 12345.0, "image": IMAGE, "label": "cat"},
            {"audio_freq": 23456.0, "image": IMAGE, "label": "dog"},
            {"audio_freq": 34567.0, "image": IMAGE, "label": "cat"},
        ]
    })
    assert status == 201 and body["imported"] == 3

    status, body = call("GET", "/memory_stats")
    assert status == 200 and body["private"] == 3 and body["labels"]["cat"] == 2

    status, body = call("GET", "/quota")
    assert status == 200 and body["used"] == 3

    status, body = call("POST", "/memories/search", {"label": "do"})
    assert status == 200 and len(body["memories"]) == 1

    status, body = call("POST", "/memories/page", {"limit": 2, "offset": 0})
    assert status == 200 and body["total"] == 3 and len(body["memories"]) == 2

    status, body = call("POST", "/memories/relabel_label", {"from": "cat", "to": "feline"})
    assert status == 200 and body["updated"] == 2

    status, body = call("POST", "/memories/forget_label", {"label": "feline"})
    assert status == 200 and body["deleted"] == 2

    status, body = call("DELETE", "/memories")
    assert status == 200 and body["deleted"] == 1

    status, body = call("GET", "/memories")
    assert status == 200 and body["memories"] == []

    status, body = call("POST", "/audit/search", {"action": "learn"})
    assert status == 200 and len(body["entries"]) == 3
