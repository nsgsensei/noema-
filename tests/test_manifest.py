import json
import tempfile
from pathlib import Path

import demo_concepts as d
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience
from noema.core.shared import SharedBase
from noema.core.tenants import SnapshotMismatch, TenantRegistry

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


def test_export_all_writes_a_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())
        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.export_all(tmp)

        manifest = json.loads((Path(tmp) / "manifest.json").read_text())

        assert manifest["version"] == 1
        assert manifest["tenants"] == ["alice"]
        assert len(manifest["base_fingerprint"]) == 64


def test_import_all_accepts_a_matching_base():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())
        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.export_all(tmp)

        restored = TenantRegistry(make_base())
        assert restored.import_all(tmp) == 1
        assert restored.private_memory_count("alice") == 1


def test_import_all_rejects_a_different_base():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())
        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.export_all(tmp)

        other = build_network(competition=True)
        other_base = SharedBase(other)
        restored = TenantRegistry(other_base)

        try:
            restored.import_all(tmp)
        except SnapshotMismatch:
            pass
        else:
            raise AssertionError("a different base should be rejected")


def test_import_all_still_works_without_a_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())
        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.export_all(tmp)

        (Path(tmp) / "manifest.json").unlink()

        restored = TenantRegistry(make_base())
        assert restored.import_all(tmp) == 1
        assert restored.private_memory_count("alice") == 1


def test_an_unsupported_version_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        registry = TenantRegistry(make_base())
        registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
        registry.export_all(tmp)

        manifest_path = Path(tmp) / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["version"] = 99
        manifest_path.write_text(json.dumps(manifest))

        restored = TenantRegistry(make_base())

        try:
            restored.import_all(tmp)
        except SnapshotMismatch:
            pass
        else:
            raise AssertionError("an unsupported version should be rejected")
