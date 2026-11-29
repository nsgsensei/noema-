import tempfile
from pathlib import Path

from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def make_api():
    path = str(Path(tempfile.mkdtemp()) / "audit.jsonl")
    return create_app(audit_path=path)


def test_clear_audit_removes_only_own_entries():
    api = make_api()
    alice = api.auth.issue("alice")
    bob = api.auth.issue("bob")

    for tenant, token in (("alice", alice), ("bob", bob)):
        api.handle(
            "POST",
            f"/tenants/{tenant}/learn",
            {"audio_freq": 12345.0, "image": IMAGE, "label": tenant},
            token=token,
        )

    status, body = api.handle("DELETE", "/tenants/alice/audit", token=alice)
    assert status == 200
    assert body["removed"] >= 1

    status, body = api.handle("GET", "/tenants/alice/audit", token=alice)
    assert body["entries"] == []

    status, body = api.handle("GET", "/tenants/bob/audit", token=bob)
    assert any(e["action"] == "learn" for e in body["entries"])


def test_clear_audit_requires_a_token():
    api = make_api()

    status, body = api.handle("DELETE", "/tenants/alice/audit")

    assert status == 401
