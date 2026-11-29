from noema.core.app import create_app


def test_export_returns_stats_and_usage():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "GET",
        "/tenants/alice/export",
        token=token,
    )

    assert status == 200
    assert body["tenant_id"] == "alice"
    assert "stats" in body
    assert "usage" in body


def test_export_requires_a_token():
    api = create_app()

    status, body = api.handle("GET", "/tenants/alice/export")

    assert status == 401
