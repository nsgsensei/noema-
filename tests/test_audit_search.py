import tempfile
from pathlib import Path

from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def make_api():
    path = str(Path(tempfile.mkdtemp()) / "audit.jsonl")
    return create_app(audit_path=path)


def test_audit_search_filters_by_action():
    api = make_api()
    token = api.auth.issue("alice")

    api.handle(
        "POST",
        "/tenants/alice/learn",
        {"audio_freq": 12345.0, "image": IMAGE, "label": "cat"},
        token=token,
    )
    api.handle("GET", "/tenants/alice/memories", token=token)
    api.handle("POST", "/tenants/alice/recall", {}, token=token)

    status, body = api.handle(
        "POST",
        "/tenants/alice/audit/search",
        {"action": "learn"},
        token=token,
    )

    assert status == 200
    assert body["entries"]
    assert all(e["action"] == "learn" for e in body["entries"])


def test_audit_search_rejects_a_bad_limit():
    api = make_api()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/audit/search",
        {"limit": 0},
        token=token,
    )

    assert status == 400
