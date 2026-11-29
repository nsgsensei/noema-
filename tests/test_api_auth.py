import demo_concepts as d
from noema.core.api import TenantAPI
from noema.core.auth import TenantAuth
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience
from noema.core.service import TenantService
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry

AUDIO = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
IMAGE = ImageEncoder(8, 8)


def make_api():
    network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            network,
            {"audio": AUDIO.encode(d.tone(freq)), "image": IMAGE.encode(picture)},
            name,
        )
    service = TenantService(TenantRegistry(SharedBase(network)))
    return TenantAPI(service, auth=TenantAuth())


def event(freq, picture):
    return {
        "audio": AUDIO.encode(d.tone(freq)),
        "image": IMAGE.encode(picture),
    }


def test_health_is_open():
    api = make_api()

    status, body = api.handle("GET", "/health")

    assert status == 200


def test_stats_requires_a_token():
    api = make_api()
    api.service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

    status, body = api.handle("GET", "/tenants/alice/stats")

    assert status == 401
    assert "token" in body["error"]


def test_stats_rejects_an_invalid_token():
    api = make_api()
    api.service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

    status, body = api.handle("GET", "/tenants/alice/stats", token="bad")

    assert status == 401


def test_stats_accepts_the_right_token():
    api = make_api()
    api.service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
    token = api.auth.issue("alice")

    status, body = api.handle("GET", "/tenants/alice/stats", token=token)

    assert status == 200
    assert body["tenant_id"] == "alice"


def test_stats_rejects_another_tenants_token():
    api = make_api()
    api.service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
    token = api.auth.issue("bob")

    status, body = api.handle("GET", "/tenants/alice/stats", token=token)

    assert status == 403


def test_delete_requires_the_right_token():
    api = make_api()
    api.service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")
    token = api.auth.issue("alice")

    status, body = api.handle("DELETE", "/tenants/alice", token=token)

    assert status == 200
    assert api.service.tenants() == []
