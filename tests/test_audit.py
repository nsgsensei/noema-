import tempfile
from pathlib import Path

import demo_concepts as d
from noema.core.audit import AuditLog
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience
from noema.core.service import TenantService
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def make_service(audit=None):
    network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            network,
            {"audio": AUDIO.encode(d.tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )
    return TenantService(TenantRegistry(SharedBase(network)), audit=audit)


def event(freq, picture):
    return {
        "audio": AUDIO.encode(d.tone(freq)),
        "image": IMAGE.encode(picture),
    }


def test_learn_writes_an_audit_entry():
    with tempfile.TemporaryDirectory() as tmp:
        audit = AuditLog(str(Path(tmp) / "audit.jsonl"))
        service = make_service(audit)

        service.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")

        entries = audit.entries()
        assert len(entries) == 1
        assert entries[0]["action"] == "learn"
        assert entries[0]["tenant_id"] == "alice"
        assert entries[0]["detail"] == "magenta"


def test_recall_and_forget_are_recorded():
    with tempfile.TemporaryDirectory() as tmp:
        audit = AuditLog(str(Path(tmp) / "audit.jsonl"))
        service = make_service(audit)

        service.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        service.recall("alice")
        service.forget("alice")

        actions = [entry["action"] for entry in audit.entries()]
        assert actions == ["learn", "recall", "forget"]


def test_entries_are_in_order():
    with tempfile.TemporaryDirectory() as tmp:
        audit = AuditLog(str(Path(tmp) / "audit.jsonl"))
        service = make_service(audit)

        service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
        service.learn("bob", event(12000.0, d.solid(0, 1, 1)), "two")

        entries = audit.entries()
        assert [entry["tenant_id"] for entry in entries] == ["alice", "bob"]


def test_no_audit_log_means_no_file():
    service = make_service()

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")

    assert service.audit is None


def test_backup_and_restore_are_recorded():
    with tempfile.TemporaryDirectory() as tmp:
        audit = AuditLog(str(Path(tmp) / "audit.jsonl"))
        service = make_service(audit)

        service.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        service.backup(str(Path(tmp) / "backup"))
        service.restore(str(Path(tmp) / "backup"))

        actions = [entry["action"] for entry in audit.entries()]
        assert actions == ["learn", "backup", "restore"]


def test_clear_removes_the_audit_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "audit.jsonl"
        audit = AuditLog(str(path))
        service = make_service(audit)

        service.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        assert path.exists()

        audit.clear()
        assert not path.exists()
        assert audit.entries() == []
