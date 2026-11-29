import demo_concepts as d
from noema.core.api import TenantAPI
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience
from noema.core.service import TenantService
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry
from noema.core.usage import UsageMeter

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
    service = TenantService(
        TenantRegistry(SharedBase(network)),
        usage=UsageMeter(),
    )
    return TenantAPI(service)


def event(freq, picture):
    return {
        "audio": AUDIO.encode(d.tone(freq)),
        "image": IMAGE.encode(picture),
    }


def test_health():
    api = make_api()

    status, body = api.handle("GET", "/health")

    assert status == 200
    assert body == {"status": "ok"}


def test_metrics():
    api = make_api()
    api.service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

    status, body = api.handle("GET", "/metrics")

    assert status == 200
    assert body["tenant_count"] == 1
    assert body["total_private_memories"] == 1


def test_list_tenants():
    api = make_api()
    api.service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

    status, body = api.handle("GET", "/tenants")

    assert status == 200
    assert body == {"tenants": ["alice"]}


def test_tenant_stats():
    api = make_api()
    api.service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

    status, body = api.handle("GET", "/tenants/alice/stats")

    assert status == 200
    assert body["tenant_id"] == "alice"
    assert body["private_memories"] == 1


def test_tenant_stats_decodes_the_id():
    api = make_api()
    tenant_id = "org/acme/user/42"
    api.service.learn(tenant_id, event(500.0, d.solid(1, 0, 1)), "one")

    status, body = api.handle("GET", "/tenants/org%2Facme%2Fuser%2F42/stats")

    assert status == 200
    assert body["tenant_id"] == tenant_id


def test_delete_tenant():
    api = make_api()
    api.service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

    status, body = api.handle("DELETE", "/tenants/alice")

    assert status == 200
    assert body == {"deleted": "alice"}
    assert api.service.tenants() == []


def test_create_tenant():
    api = make_api()

    status, body = api.handle("POST", "/tenants", {"tenant_id": "alice"})

    assert status == 201
    assert body["tenant_id"] == "alice"
    assert api.service.tenants() == ["alice"]


def test_create_tenant_requires_an_id():
    api = make_api()

    status, body = api.handle("POST", "/tenants", {})

    assert status == 400
    assert "tenant_id" in body["error"]


def test_usage_endpoint():
    api = make_api()
    api.service.learn("alice", event(500.0, d.solid(1, 0, 1)), "one")

    status, body = api.handle("GET", "/usage")

    assert status == 200
    assert body["usage"]["alice"]["learn"] == 1


def test_unknown_path_returns_404():
    api = make_api()

    status, body = api.handle("GET", "/nope")

    assert status == 404
    assert body == {"error": "not found"}
