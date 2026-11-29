import tempfile
from pathlib import Path

import demo_concepts as d
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience
from noema.core.service import TenantService
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def make_service():
    network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            network,
            {"audio": AUDIO.encode(d.tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )
    return TenantService(TenantRegistry(SharedBase(network)))


def event(freq, picture):
    return {
        "audio": AUDIO.encode(d.tone(freq)),
        "image": IMAGE.encode(picture),
    }


def test_learn_and_recall_through_the_service():
    service = make_service()

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")

    assert service.recall("alice") == 1.0
    assert service.stats("alice")["private_memories"] == 1


def test_stats_reports_base_and_private_counts():
    service = make_service()

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")

    stats = service.stats("alice")

    assert stats["base_memories"] == 6
    assert stats["private_memories"] == 1
    assert stats["tenant_id"] == "alice"


def test_forget_removes_the_tenant():
    service = make_service()
    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")

    service.forget("alice")

    assert service.tenants() == []


def test_export_and_import_through_the_service():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "alice.pkl")
        service = make_service()

        service.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        service.export_tenant("alice", path)
        service.forget("alice")
        service.import_tenant("alice", path)

        assert service.stats("alice")["private_memories"] == 1
        assert service.recall("alice") == 1.0


def test_backup_and_restore_through_the_service():
    with tempfile.TemporaryDirectory() as tmp:
        service = make_service()

        service.learn("alice", event(500.0, d.solid(1, 0, 1)), "alice magenta")
        service.learn("bob", event(12000.0, d.solid(0, 1, 1)), "bob cyan")
        service.backup(tmp)

        restored = make_service()
        count = restored.restore(tmp)

        assert count == 2
        assert restored.stats("alice")["private_memories"] == 1
        assert restored.stats("bob")["private_memories"] == 1


def test_the_service_lists_tenants():
    service = make_service()

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
    service.learn("bob", event(12000.0, d.solid(0, 1, 1)), "cyan")

    assert sorted(service.tenants()) == ["alice", "bob"]
