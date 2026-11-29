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
    return TenantService(
        TenantRegistry(SharedBase(network)),
        auth=TenantAuth(),
    )


def test_forget_revokes_the_tenant_tokens():
    service = make_service()
    token = service.auth.issue("alice")

    service.forget("alice")

    assert service.auth.verify(token) is None


def test_forget_leaves_other_tenants_tokens_alone():
    service = make_service()
    alice = service.auth.issue("alice")
    bob = service.auth.issue("bob")

    service.forget("alice")

    assert service.auth.verify(alice) is None
    assert service.auth.verify(bob) == "bob"


def test_forget_without_auth_still_works():
    service = make_service()
    service.auth = None

    service.forget("alice")

    assert service.tenants() == []


def test_revoked_token_cannot_read_stats():
    service = make_service()
    token = service.auth.issue("alice")
    service.forget("alice")

    try:
        service.stats_as(token)
    except PermissionError:
        pass
    else:
        raise AssertionError("a revoked token should be rejected")
