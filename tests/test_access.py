import http.client
import tempfile
import threading
from pathlib import Path

import demo_concepts as d
from noema.core.access import AccessLog
from noema.core.api import TenantAPI
from noema.core.auth import TenantAuth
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
    service = TenantService(TenantRegistry(SharedBase(network)))
    return TenantAPI(service, auth=TenantAuth())


def with_server(access_log, fn):
    api = make_api()
    server = make_server(api, port=0, access_log=access_log)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        fn(host, port, api)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_health_request_is_logged():
    with tempfile.TemporaryDirectory() as tmp:
        log = AccessLog(str(Path(tmp) / "access.jsonl"))

        def check(host, port, api):
            conn = http.client.HTTPConnection(host, port, timeout=2)
            conn.request("GET", "/health")
            response = conn.getresponse()
            response.read()
            conn.close()
            assert response.status == 200

        with_server(log, check)

        entries = log.entries()
        assert len(entries) == 1
        assert entries[0]["method"] == "GET"
        assert entries[0]["path"] == "/health"
        assert entries[0]["status"] == 200
        assert entries[0]["latency_ms"] >= 0


def test_authenticated_request_logs_the_tenant():
    with tempfile.TemporaryDirectory() as tmp:
        log = AccessLog(str(Path(tmp) / "access.jsonl"))

        def check(host, port, api):
            token = api.auth.issue("alice")
            conn = http.client.HTTPConnection(host, port, timeout=2)
            conn.request("GET", "/tenants/alice/stats", headers={"Authorization": f"Bearer {token}"})
            response = conn.getresponse()
            response.read()
            conn.close()
            assert response.status == 200

        with_server(log, check)

        entries = log.entries()
        assert entries[0]["tenant_id"] == "alice"


def test_a_rejected_request_is_still_logged():
    with tempfile.TemporaryDirectory() as tmp:
        log = AccessLog(str(Path(tmp) / "access.jsonl"))

        def check(host, port, api):
            conn = http.client.HTTPConnection(host, port, timeout=2)
            conn.request("GET", "/tenants/alice/stats")
            response = conn.getresponse()
            response.read()
            conn.close()
            assert response.status == 401

        with_server(log, check)

        entries = log.entries()
        assert entries[0]["status"] == 401
