from noema.core.app import create_app


def test_openapi_is_public():
    api = create_app()
    status, body = api.handle("GET", "/openapi.json")

    assert status == 200
    assert body["openapi"] == "3.0.0"
    assert "/health" in body["paths"]
    assert "/tenants/{tenant_id}/learn" in body["paths"]
