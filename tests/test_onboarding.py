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


def test_create_returns_a_token():
    api = make_api()

    status, body = api.handle("POST", "/tenants", {"tenant_id": "alice"})

    assert status == 201
    assert body["tenant_id"] == "alice"
    assert body["token"]
    assert api.auth.verify(body["token"]) == "alice"


def test_create_rejects_a_duplicate_tenant():
    api = make_api()
    api.handle("POST", "/tenants", {"tenant_id": "alice"})

    status, body = api.handle("POST", "/tenants", {"tenant_id": "alice"})

    assert status == 409
    assert "already exists" in body["error"]


def test_create_without_auth_returns_no_token():
    api = make_api()
    api.auth = None

    status, body = api.handle("POST", "/tenants", {"tenant_id": "alice"})

    assert status == 201
    assert body["token"] is None


def test_the_new_token_can_read_stats():
    api = make_api()
    _, created = api.handle("POST", "/tenants", {"tenant_id": "alice"})

    status, body = api.handle(
        "GET",
        "/tenants/alice/stats",
        token=created["token"],
    )

    assert status == 200
    assert body["tenant_id"] == "alice"
