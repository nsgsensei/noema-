from noema.core.app import create_app


def test_reset_clears_tenant_usage():
    api = create_app()
    token = api.auth.issue("alice")
    api.service.usage.record("alice", "learn")

    status, body = api.handle(
        "DELETE",
        "/tenants/alice/usage",
        token=token,
    )

    assert status == 200
    assert body["usage"] == {}


def test_reset_requires_a_token():
    api = create_app()

    status, body = api.handle("DELETE", "/tenants/alice/usage")

    assert status == 401
