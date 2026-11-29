import demo_concepts as d
from noema.core.api import TenantAPI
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
    return TenantAPI(TenantService(TenantRegistry(SharedBase(network))))


def test_ready_returns_200():
    api = make_api()

    status, body = api.handle("GET", "/ready")

    assert status == 200
    assert body["status"] == "ready"
    assert body["checks"] == {"base": True, "registry": True}


def test_health_still_returns_200():
    api = make_api()

    status, body = api.handle("GET", "/health")

    assert status == 200
    assert body == {"status": "ok"}
