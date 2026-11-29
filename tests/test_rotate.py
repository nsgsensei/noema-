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


def test_rotate_returns_a_new_token():
    auth = TenantAuth()
    old = auth.issue("alice")

    new = auth.rotate(old)

    assert new is not None
    assert new != old
    assert auth.verify(new) == "alice"


def test_rotate_invalidates_the_old_token():
    auth = TenantAuth()
    old = auth.issue("alice")

    auth.rotate(old)

    assert auth.verify(old) is None


def test_rotate_an_unknown_token_returns_none():
    auth = TenantAuth()

    assert auth.rotate("missing") is None


def test_rotate_endpoint_returns_a_working_token():
    api = make_api()
    old = api.auth.issue("alice")

    status, body = api.handle("POST", "/auth/rotate", token=old)

    assert status == 200
    assert api.auth.verify(body["token"]) == "alice"
    assert api.auth.verify(old) is None


def test_rotate_endpoint_rejects_a_missing_token():
    api = make_api()

    status, body = api.handle("POST", "/auth/rotate")

    assert status == 401


def test_rotate_endpoint_rejects_an_invalid_token():
    api = make_api()

    status, body = api.handle("POST", "/auth/rotate", token="bad")

    assert status == 401
