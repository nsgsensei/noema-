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


def test_first_replay_new_applies_everything():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "tenants.pkl")
        journal = TenantJournal(path)
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.learn("bob", event(12000.0, d.solid(0, 1, 1)), "cyan")

        restored = TenantRegistry(make_base(), journal=TenantJournal(path))
        applied = restored.journal.replay_new(restored)

        assert applied == 2
        assert restored.private_memory_count("alice") == 1
        assert restored.private_memory_count("bob") == 1


def test_second_replay_new_applies_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "tenants.pkl")
        journal = TenantJournal(path)
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")

        restored = TenantRegistry(make_base(), journal=TenantJournal(path))
        assert restored.journal.replay_new(restored) == 1
        assert restored.journal.replay_new(restored) == 0
        assert restored.private_memory_count("alice") == 1


def test_replay_new_applies_only_new_records():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "tenants.pkl")
        journal = TenantJournal(path)
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

        restored = TenantRegistry(make_base(), journal=TenantJournal(path))
        assert restored.journal.replay_new(restored) == 1

        registry.learn("alice", event(12000.0, d.solid(0, 1, 1)), "two")

        assert restored.journal.replay_new(restored) == 1
        assert restored.private_memory_count("alice") == 2


def test_compact_resets_the_cursor():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "tenants.pkl")
        journal = TenantJournal(path)
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
        registry.delete("alice")

        journal.compact()
        assert journal._read_cursor() == 0


def test_a_stale_cursor_replays_from_the_start():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "tenants.pkl")
        journal = TenantJournal(path)
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

        journal._write_cursor(99)

        restored = TenantRegistry(make_base(), journal=TenantJournal(path))
        assert restored.journal.replay_new(restored) == 1
        assert restored.private_memory_count("alice") == 1


def test_clear_removes_the_cursor():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tenants.pkl"
        journal = TenantJournal(str(path))
        registry = TenantRegistry(make_base(), journal=journal)

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
        journal.replay(registry)
        assert journal.cursor_path.exists()

        journal.clear()
        assert not path.exists()
        assert not journal.cursor_path.exists()
