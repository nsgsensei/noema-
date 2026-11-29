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
    service = TenantService(TenantRegistry(SharedBase(network)), usage=UsageMeter())
    return TenantAPI(service)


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


def test_health_over_http():
    def check(host, port, api):
        conn = http.client.HTTPConnection(host, port, timeout=2)
        conn.request("GET", "/health")
        response = conn.getresponse()
        body = response.read()
        conn.close()
        assert response.status == 200
        assert b'"status": "ok"' in body

    with_server(check)


def test_metrics_over_http():
    def check(host, port, api):
        conn = http.client.HTTPConnection(host, port, timeout=2)
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        body = response.read()
        conn.close()
        assert response.status == 200
        assert b'"tenant_count"' in body

    with_server(check)


def test_create_and_delete_over_http():
    def check(host, port, api):
        conn = http.client.HTTPConnection(host, port, timeout=2)
        conn.request("POST", "/tenants", body=b'{"tenant_id": "alice"}', headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        response.read()
        assert response.status == 201

        conn.request("DELETE", "/tenants/alice")
        response = conn.getresponse()
        body = response.read()
        conn.close()
        assert response.status == 200
        assert b'"deleted": "alice"' in body

    with_server(check)
