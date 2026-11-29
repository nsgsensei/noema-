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


def test_export_then_import_restores_private_memories():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "alice.pkl")
        registry = TenantRegistry(make_base())

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.export_tenant("alice", path)
        registry.delete("alice")

        registry.import_tenant("alice", path)

        assert registry.private_memory_count("alice") == 1
        assert registry.recall_accuracy("alice") == 1.0


def test_import_does_not_touch_the_base():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "alice.pkl")
        registry = TenantRegistry(make_base())

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.export_tenant("alice", path)

        before = len(registry.base.network.truth)
        registry.import_tenant("alice", path)

        assert len(registry.base.network.truth) == before


def test_import_does_not_affect_other_tenants():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "alice.pkl")
        registry = TenantRegistry(make_base())

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "alice magenta")
        registry.learn("bob", event(12000.0, d.solid(0, 1, 1)), "bob cyan")
        registry.export_tenant("alice", path)

        registry.delete("alice")
        registry.import_tenant("alice", path)

        assert registry.private_memory_count("bob") == 1
        assert registry.recall_accuracy("bob") == 1.0


def test_exporting_an_unknown_tenant_raises():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())

        try:
            registry.export_tenant("nobody", str(Path(tmp) / "nobody.pkl"))
        except KeyError:
            pass
        else:
            raise AssertionError("exporting an unknown tenant should raise")


def test_importing_an_empty_tenant_id_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())

        try:
            registry.import_tenant("", str(Path(tmp) / "empty.pkl"))
        except ValueError:
            pass
        else:
            raise AssertionError("an empty tenant id should be rejected")


def test_a_snapshot_can_replace_an_existing_tenant():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "alice.pkl")
        registry = TenantRegistry(make_base())

        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
        registry.export_tenant("alice", path)

        registry.learn("alice", event(12000.0, d.solid(0, 1, 1)), "two")
        assert registry.private_memory_count("alice") == 2

        registry.import_tenant("alice", path)

        assert registry.private_memory_count("alice") == 1
