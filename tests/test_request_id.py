import threading
import urllib.request

from noema.core.app import create_app
from noema.core.http_server import make_server


def start_server():
    api = create_app()
    server = make_server(api, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_response_has_a_request_id():
    server, thread = start_server()
    try:
        url = f"http://127.0.0.1:{server.server_port}/health"
        with urllib.request.urlopen(url) as response:
            assert response.headers["X-Request-ID"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_client_request_id_is_echoed():
    server, thread = start_server()
    try:
        url = f"http://127.0.0.1:{server.server_port}/health"
        request = urllib.request.Request(url, headers={"X-Request-ID": "abc-123"})
        with urllib.request.urlopen(request) as response:
            assert response.headers["X-Request-ID"] == "abc-123"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
