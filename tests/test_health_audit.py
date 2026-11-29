import tempfile
from pathlib import Path

from noema.core.app import create_app


def test_health_reports_audit_off_by_default():
    api = create_app()

    status, body = api.handle("GET", "/health")

    assert status == 200
    assert body["status"] == "ok"
    assert body["audit"] is False


def test_health_reports_audit_on_when_configured():
    path = str(Path(tempfile.mkdtemp()) / "audit.jsonl")
    api = create_app(audit_path=path)

    status, body = api.handle("GET", "/health")

    assert status == 200
    assert body["audit"] is True
