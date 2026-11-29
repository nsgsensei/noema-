from noema.core.app import create_app


def test_quota_reports_used_and_limit():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle("GET", "/tenants/alice/quota", token=token)

    assert status == 200
    assert body["tenant_id"] == "alice"
    assert body["used"] == 0
    assert "limit" in body


def test_quota_requires_a_token():
    api = create_app()

    status, body = api.handle("GET", "/tenants/alice/quota")

    assert status == 401
