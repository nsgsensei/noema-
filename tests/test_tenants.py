import demo_concepts as d
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def make_registry():
    network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            network,
            {"audio": AUDIO.encode(d.tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )
    return TenantRegistry(SharedBase(network))


def event(freq, picture):
    return {
        "audio": AUDIO.encode(d.tone(freq)),
        "image": IMAGE.encode(picture),
    }


def test_registry_starts_empty():
    registry = make_registry()

    assert registry.tenant_count() == 0
    assert registry.tenant_ids() == []


def test_first_use_creates_one_overlay():
    registry = make_registry()

    registry.overlay("alice")

    assert registry.tenant_count() == 1
    assert registry.tenant_ids() == ["alice"]


def test_the_same_tenant_gets_the_same_overlay():
    registry = make_registry()

    first = registry.overlay("alice")
    second = registry.overlay("alice")

    assert first is second
    assert registry.tenant_count() == 1


def test_each_tenant_gets_a_different_overlay():
    registry = make_registry()

    alice = registry.overlay("alice")
    bob = registry.overlay("bob")

    assert alice is not bob
    assert registry.tenant_count() == 2


def test_learning_is_routed_to_the_right_tenant():
    registry = make_registry()

    registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")

    assert registry.private_memory_count("alice") == 1
    assert registry.private_memory_count("bob") == 0


def test_tenants_do_not_share_private_memories():
    registry = make_registry()

    registry.learn("alice", event(500.0, d.solid(1, 0, 1)), "alice magenta")
    registry.learn("bob", event(12000.0, d.solid(0, 1, 1)), "bob cyan")

    assert registry.private_memory_count("alice") == 1
    assert registry.private_memory_count("bob") == 1
    assert registry.recall_accuracy("alice") == 1.0
    assert registry.recall_accuracy("bob") == 1.0


def test_every_tenant_starts_with_the_base_memories():
    registry = make_registry()

    assert registry.recall_accuracy("alice") == 1.0
    assert registry.recall_accuracy("bob") == 1.0
    assert registry.overlay("alice").base_memory_count() == 6


def test_an_empty_tenant_id_is_rejected():
    registry = make_registry()

    try:
        registry.overlay("")
    except ValueError:
        pass
    else:
        raise AssertionError("empty tenant id should be rejected")


def test_the_base_is_unchanged_after_many_tenants_learn():
    registry = make_registry()
    base = registry.base.network
    before = len(base.truth)

    for i in range(5):
        registry.learn(
            f"tenant-{i}",
            event(500.0 + i * 100.0, d.solid(1, 0, 1)),
            f"memory-{i}",
        )

    assert len(base.truth) == before
    assert registry.tenant_count() == 5
