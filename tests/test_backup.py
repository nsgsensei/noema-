import tempfile
from pathlib import Path

import demo_concepts as d
from noema.core.encoders import AudioEncoder, ImageEncoder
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


def test_export_all_writes_one_file_per_tenant():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())
        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "alice magenta")
        registry.learn("bob", event(12000.0, d.solid(0, 1, 1)), "bob cyan")

        paths = registry.export_all(tmp)

        assert len(paths) == 2
        assert len(list(Path(tmp).glob("*.pkl"))) == 2


def test_import_all_restores_every_tenant():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())
        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "alice magenta")
        registry.learn("bob", event(12000.0, d.solid(0, 1, 1)), "bob cyan")
        registry.export_all(tmp)

        restored = TenantRegistry(make_base())
        count = restored.import_all(tmp)

        assert count == 2
        assert restored.private_memory_count("alice") == 1
        assert restored.private_memory_count("bob") == 1
        assert restored.recall_accuracy("alice") == 1.0
        assert restored.recall_accuracy("bob") == 1.0


def test_import_all_does_not_touch_the_base():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())
        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.export_all(tmp)

        restored = TenantRegistry(make_base())
        before = len(restored.base.network.truth)
        restored.import_all(tmp)

        assert len(restored.base.network.truth) == before


def test_import_all_on_a_missing_directory_returns_zero():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())

        assert registry.import_all(str(Path(tmp) / "missing")) == 0


def test_tenant_ids_with_slashes_survive_the_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())
        tenant_id = "org/acme/user/42"

        registry.learn(tenant_id, event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.export_all(tmp)

        restored = TenantRegistry(make_base())
        restored.import_all(tmp)

        assert restored.private_memory_count(tenant_id) == 1
        assert restored.recall_accuracy(tenant_id) == 1.0


def test_import_all_overwrites_an_existing_tenant():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())
        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
        registry.export_all(tmp)

        restored = TenantRegistry(make_base())
        restored.learn("alice", event(12000.0, d.solid(0, 1, 1)), "two")
        assert restored.private_memory_count("alice") == 1

        restored.import_all(tmp)

        assert restored.private_memory_count("alice") == 1
        assert restored.recall_accuracy("alice") == 1.0
