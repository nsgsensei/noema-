import tempfile
from pathlib import Path

from noema.core.app import create_app
from noema.core.audit import AuditLog

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def make_api():
    api = create_app()
    api.service.audit = AuditLog(str(Path(tempfile.mkdtemp()) / "audit.jsonl"))
    return api


def test_audit_returns_only_own_entries():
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

    status, body = api.handle("GET", "/tenants/alice/audit", token=alice)

    assert status == 200
    assert body["entries"]
    assert all(e["tenant_id"] == "alice" for e in body["entries"])


def test_audit_requires_a_token():
    api = make_api()

    status, body = api.handle("GET", "/tenants/alice/audit")

    assert status == 401
