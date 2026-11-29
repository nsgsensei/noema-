import tempfile
from pathlib import Path

from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_audit_path_enables_logging():
    path = str(Path(tempfile.mkdtemp()) / "audit.jsonl")
    api = create_app(audit_path=path)
    token = api.auth.issue("alice")

    api.handle(
        "POST",
        "/tenants/alice/learn",
        {"audio_freq": 12345.0, "image": IMAGE, "label": "cat"},
        token=token,
    )

    status, body = api.handle("GET", "/tenants/alice/audit", token=token)

    assert status == 200
    assert any(e["action"] == "learn" for e in body["entries"])


def test_audit_is_off_by_default():
    api = create_app()

    assert api.service.audit is None
