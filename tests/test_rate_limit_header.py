import threading
import urllib.request

from noema.core.app import create_app
from noema.core.http_server import make_server


class FakeLimiter:
    def remaining(self, tenant_id):
        return 7


def start_server():
    api = create_app()
    api.service.limiter = FakeLimiter()
    token = api.auth.issue("alice")
    server = make_server(api, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, token


def test_tenant_response_has_remaining_requests():
    server, thread, token = start_server()
    try:
        url = f"http://127.0.0.1:{server.server_port}/tenants/alice/stats"
        request = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(request) as response:
            assert response.headers["X-RateLimit-Remaining"] == "7"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
