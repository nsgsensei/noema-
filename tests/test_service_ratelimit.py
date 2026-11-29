import demo_concepts as d
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience
from noema.core.ratelimit import TenantRateLimiter
from noema.core.service import RateLimitExceeded, TenantService
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def make_service(limiter=None):
    network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            network,
            {"audio": AUDIO.encode(d.tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )
    return TenantService(TenantRegistry(SharedBase(network)), limiter=limiter)


def event(freq, picture):
    return {
        "audio": AUDIO.encode(d.tone(freq)),
        "image": IMAGE.encode(picture),
    }


def test_learn_consumes_a_token():
    service = make_service(TenantRateLimiter(capacity=1, refill_per_second=1.0))

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

    try:
        service.learn("alice", event(12000.0, d.solid(0, 1, 1)), "two")
    except RateLimitExceeded:
        pass
    else:
        raise AssertionError("the second learn should be rate limited")


def test_recall_consumes_a_token():
    service = make_service(TenantRateLimiter(capacity=1, refill_per_second=1.0))
    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

    try:
        service.recall("alice")
    except RateLimitExceeded:
        pass
    else:
        raise AssertionError("recall should be rate limited")


def test_tenants_have_separate_budgets():
    service = make_service(TenantRateLimiter(capacity=1, refill_per_second=1.0))

    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "alice one")
    service.learn("bob", event(12000.0, d.solid(0, 1, 1)), "bob one")

    assert service.stats("alice")["private_memories"] == 1
    assert service.stats("bob")["private_memories"] == 1


def test_no_limiter_means_unlimited_calls():
    service = make_service()

    for i in range(5):
        service.learn("alice", event(500.0 + i * 100.0, d.solid(1, 0, 1)), f"m{i}")

    assert service.stats("alice")["private_memories"] > 0


def test_the_error_names_the_tenant():
    service = make_service(TenantRateLimiter(capacity=1, refill_per_second=1.0))
    service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

    try:
        service.learn("alice", event(12000.0, d.solid(0, 1, 1)), "two")
    except RateLimitExceeded as exc:
        message = str(exc)
    else:
        raise AssertionError("expected RateLimitExceeded")

    assert "alice" in message
