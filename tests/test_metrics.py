import demo_concepts as d
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience
from noema.core.service import TenantService
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry
from noema.core.usage import UsageMeter

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def make_service(usage=None):
    network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            network,
            {"audio": AUDIO.encode(d.tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )
    return TenantService(TenantRegistry(SharedBase(network)), usage=usage)


def event(freq, picture):
    return {
        "audio": AUDIO.encode(d.tone(freq)),
        "image": IMAGE.encode(picture),
    }


def test_metrics_on_an_empty_service():
    service = make_service()

    metrics = service.metrics()

    assert metrics["tenant_count"] == 0
    assert metrics["total_private_memories"] == 0
    assert metrics["base_memories"] == 0
    assert metrics["usage"] == {}


def test_metrics_counts_tenants_and_memories():
    service = make_service()

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "alice one")
    service.learn("bob", event(12000.0, d.solid(0, 1, 1)), "bob one")

    metrics = service.metrics()

    assert metrics["tenant_count"] == 2
    assert metrics["total_private_memories"] == 2
    assert metrics["base_memories"] == 6


def test_metrics_includes_usage():
    usage = UsageMeter()
    service = make_service(usage)

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
    service.recall("alice")

    metrics = service.metrics()

    assert metrics["usage"]["alice"] == {"learn": 1, "recall": 1}


def test_metrics_usage_is_a_copy():
    usage = UsageMeter()
    service = make_service(usage)

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
    metrics = service.metrics()
    metrics["usage"]["alice"]["learn"] = 99

    assert usage.usage("alice")["learn"] == 1
