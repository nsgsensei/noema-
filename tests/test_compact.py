import tempfile
from pathlib import Path

import demo_concepts as d
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.journal import TenantJournal
from noema.core.network import build_network, learn_experience
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def make_base():
    network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            network,
            {"audio": AUDIO.encode(d.tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )
    return SharedBase(network)


def event(freq, picture):
    return {
        "audio": AUDIO.encode(d.tone(freq)),
        "image": IMAGE.encode(picture),
    }


def test_compact_removes_learning_events_for_a_deleted_tenant():
    with tempfile.TemporaryDirectory() as tmp:
        journal = TenantJournal(str(Path(tmp) / "tenants.pkl"))
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.learn("alice", event(12000.0, d.solid(0, 1, 1)), "cyan")
        registry.delete("alice")

        removed = journal.compact()

        assert removed == 2
        records = journal.records()
        assert len(records) == 1
        assert records[0]["type"] == "delete"


def test_compact_keeps_other_tenants():
    with tempfile.TemporaryDirectory() as tmp:
        journal = TenantJournal(str(Path(tmp) / "tenants.pkl"))
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "alice magenta")
        registry.learn("bob", event(12000.0, d.solid(0, 1, 1)), "bob cyan")
        registry.delete("alice")

        journal.compact()

        records = journal.records()
        assert len(records) == 2
        assert records[0]["tenant_id"] == "bob"
        assert records[1]["type"] == "delete"


def test_compact_keeps_a_recreated_tenant():
    with tempfile.TemporaryDirectory() as tmp:
        journal = TenantJournal(str(Path(tmp) / "tenants.pkl"))
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "old magenta")
        registry.delete("alice")
        registry.learn("alice", event(12000.0, d.solid(0, 1, 1)), "new cyan")

        journal.compact()

        records = journal.records()
        assert len(records) == 2
        assert records[0]["type"] == "delete"
        assert records[1]["label"] == "new cyan"


def test_replay_after_compact_still_forgets_the_deleted_tenant():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "tenants.pkl")
        journal = TenantJournal(path)
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.delete("alice")
        journal.compact()

        restored = TenantRegistry(make_base(), journal=TenantJournal(path))
        restored.journal.replay(restored)

        assert restored.tenant_count() == 0


def test_replay_after_compact_keeps_a_recreated_tenant():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "tenants.pkl")
        journal = TenantJournal(path)
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "old magenta")
        registry.delete("alice")
        registry.learn("alice", event(12000.0, d.solid(0, 1, 1)), "new cyan")
        journal.compact()

        restored = TenantRegistry(make_base(), journal=TenantJournal(path))
        restored.journal.replay(restored)

        assert restored.private_memory_count("alice") == 1
        assert restored.recall_accuracy("alice") == 1.0


def test_compact_on_an_empty_journal_is_safe():
    with tempfile.TemporaryDirectory() as tmp:
        journal = TenantJournal(str(Path(tmp) / "missing.pkl"))

        assert journal.compact() == 0
        assert journal.records() == []
