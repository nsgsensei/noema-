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


def test_learn_and_recall_are_counted():
    usage = UsageMeter()
    service = make_service(usage)

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "magenta")
    service.recall("alice")

    assert usage.usage("alice") == {"learn": 1, "recall": 1}
    assert usage.total("alice") == 2


def test_tenants_are_counted_separately():
    usage = UsageMeter()
    service = make_service(usage)

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "alice one")
    service.learn("bob", event(12000.0, d.solid(0, 1, 1)), "bob one")
    service.learn("bob", event(4500.0, d.solid(0.5, 0, 1)), "bob two")

    assert usage.total("alice") == 1
    assert usage.total("bob") == 2


def test_reset_clears_one_tenant():
    usage = UsageMeter()
    service = make_service(usage)

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
    service.learn("bob", event(12000.0, d.solid(0, 1, 1)), "two")

    usage.reset("alice")

    assert usage.total("alice") == 0
    assert usage.total("bob") == 1


def test_no_meter_means_no_counting():
    service = make_service()

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

    assert service.usage is None


def test_usage_lists_tenants():
    usage = UsageMeter()
    service = make_service(usage)

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
    service.learn("bob", event(12000.0, d.solid(0, 1, 1)), "two")

    assert sorted(usage.tenants()) == ["alice", "bob"]
