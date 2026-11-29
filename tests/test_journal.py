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


def test_journal_writes_one_record_per_learning_event():
    with tempfile.TemporaryDirectory() as tmp:
        journal = TenantJournal(str(Path(tmp) / "tenants.pkl"))
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.learn("bob", event(12000.0, d.solid(0, 1, 1)), "cyan")

        assert len(journal.records()) == 2


def test_replay_rebuilds_private_memories():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "tenants.pkl")
        journal = TenantJournal(path)
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.learn("bob", event(12000.0, d.solid(0, 1, 1)), "cyan")

        restored = TenantRegistry(make_base(), journal=TenantJournal(path))
        replayed = restored.journal.replay(restored)

        assert replayed == 2
        assert restored.private_memory_count("alice") == 1
        assert restored.private_memory_count("bob") == 1
        assert restored.recall_accuracy("alice") == 1.0
        assert restored.recall_accuracy("bob") == 1.0


def test_replay_keeps_tenants_isolated():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "tenants.pkl")
        journal = TenantJournal(path)
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "alice magenta")

        restored = TenantRegistry(make_base(), journal=TenantJournal(path))
        restored.journal.replay(restored)

        assert restored.private_memory_count("alice") == 1
        assert restored.private_memory_count("bob") == 0


def test_replay_does_not_touch_the_base():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "tenants.pkl")
        journal = TenantJournal(path)
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")

        restored = TenantRegistry(make_base(), journal=TenantJournal(path))
        before = len(restored.base.network.truth)
        restored.journal.replay(restored)

        assert len(restored.base.network.truth) == before


def test_an_empty_journal_replays_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        journal = TenantJournal(str(Path(tmp) / "missing.pkl"))
        registry = TenantRegistry(make_base(), journal=journal)

        assert journal.records() == []
        assert journal.replay(registry) == 0
        assert registry.tenant_count() == 0


def test_clear_removes_the_journal():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tenants.pkl"
        journal = TenantJournal(str(path))
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        assert path.exists()

        journal.clear()
        assert not path.exists()
        assert journal.records() == []
