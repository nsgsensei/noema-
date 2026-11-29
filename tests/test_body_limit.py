import http.client
import threading

import demo_concepts as d
from noema.core.api import TenantAPI
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.http_server import make_server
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


def with_server(max_body_bytes, fn):
    api = make_api()
    server = make_server(api, port=0, max_body_bytes=max_body_bytes)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        fn(host, port, api)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_a_small_body_is_accepted():
    def check(host, port, api):
        conn = http.client.HTTPConnection(host, port, timeout=2)
        body = b'{"tenant_id": "alice"}'
        conn.request("POST", "/tenants", body=body, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        response.read()
        conn.close()
        assert response.status == 201

    with_server(1024, check)


def test_an_oversized_body_is_rejected():
    def check(host, port, api):
        conn = http.client.HTTPConnection(host, port, timeout=2)
        body = b'{"tenant_id": "' + b"a" * 100 + b'"}'
        conn.request("POST", "/tenants", body=body, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        payload = response.read()
        conn.close()
        assert response.status == 413
        assert b"too large" in payload

    with_server(10, check)


def test_the_limit_does_not_affect_get():
    def check(host, port, api):
        conn = http.client.HTTPConnection(host, port, timeout=2)
        conn.request("GET", "/health")
        response = conn.getresponse()
        response.read()
        conn.close()
        assert response.status == 200

    with_server(1, check)
