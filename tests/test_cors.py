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


def with_server(fn):
    api = make_api()
    server = make_server(api, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        fn(host, port, api)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_get_has_cors_headers():
    def check(host, port, api):
        conn = http.client.HTTPConnection(host, port, timeout=2)
        conn.request("GET", "/health")
        response = conn.getresponse()
        response.read()
        conn.close()
        assert response.getheader("Access-Control-Allow-Origin") == "*"

    with_server(check)


def test_options_preflight_returns_204():
    def check(host, port, api):
        conn = http.client.HTTPConnection(host, port, timeout=2)
        conn.request("OPTIONS", "/tenants")
        response = conn.getresponse()
        response.read()
        conn.close()
        assert response.status == 204
        assert response.getheader("Access-Control-Allow-Methods") == "GET, POST, DELETE, OPTIONS"

    with_server(check)


def test_options_allows_authorization_header():
    def check(host, port, api):
        conn = http.client.HTTPConnection(host, port, timeout=2)
        conn.request("OPTIONS", "/tenants")
        response = conn.getresponse()
        response.read()
        conn.close()
        assert "Authorization" in response.getheader("Access-Control-Allow-Headers")

    with_server(check)
