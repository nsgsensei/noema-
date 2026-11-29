import demo_concepts as d
from noema.core.auth import TenantAuth
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience
from noema.core.service import TenantService
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def make_service():
    network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            network,
            {"audio": AUDIO.encode(d.tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )
    return TenantService(TenantRegistry(SharedBase(network)), auth=TenantAuth())


def event(freq, picture):
    return {
        "audio": AUDIO.encode(d.tone(freq)),
        "image": IMAGE.encode(picture),
    }


def test_a_valid_token_learns_for_its_tenant():
    service = make_service()
    token = service.auth.issue("alice")

    service.learn_as(token, event(500.0, d.solid(1, 0, 1)), "magenta")

    assert service.stats("alice")["private_memories"] == 1


def test_a_valid_token_recalls_for_its_tenant():
    service = make_service()
    token = service.auth.issue("alice")
    service.learn_as(token, event(500.0, d.solid(1, 0, 1)), "magenta")

    assert service.recall_as(token) == 1.0


def test_an_invalid_token_is_rejected():
    service = make_service()

    try:
        service.learn_as("bad-token", event(500.0, d.solid(1, 0, 1)), "magenta")
    except PermissionError:
        pass
    else:
        raise AssertionError("an invalid token should be rejected")


def test_a_revoked_token_is_rejected():
    service = make_service()
    token = service.auth.issue("alice")
    service.auth.revoke(token)

    try:
        service.recall_as(token)
    except PermissionError:
        pass
    else:
        raise AssertionError("a revoked token should be rejected")


def test_calls_without_auth_configured_are_rejected():
    service = make_service()
    service.auth = None

    try:
        service.recall_as("any-token")
    except RuntimeError:
        pass
    else:
        raise AssertionError("missing auth should raise")


def test_forget_as_removes_the_token_tenant():
    service = make_service()
    token = service.auth.issue("alice")
    service.learn_as(token, event(500.0, d.solid(1, 0, 1)), "magenta")

    service.forget_as(token)

    assert service.tenants() == []


def test_stats_as_returns_the_token_tenant():
    service = make_service()
    token = service.auth.issue("alice")
    service.learn_as(token, event(500.0, d.solid(1, 0, 1)), "magenta")

    stats = service.stats_as(token)

    assert stats["tenant_id"] == "alice"
    assert stats["private_memories"] == 1
