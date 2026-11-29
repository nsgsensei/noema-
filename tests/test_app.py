from noema.core.app import create_app


def test_create_app_returns_a_working_api():
    app = create_app()

    status, body = app.handle("GET", "/health")

    assert status == 200
    assert body == {"status": "ok"}


def test_create_app_has_auth_by_default():
    app = create_app()

    assert app.auth is not None


def test_create_app_can_disable_auth():
    app = create_app(with_auth=False)

    assert app.auth is None


def test_create_app_has_usage_by_default():
    app = create_app()

    assert app.service.usage is not None


def test_create_app_can_disable_usage():
    app = create_app(with_usage=False)

    assert app.service.usage is None


def test_ready_endpoint_works_from_the_factory():
    app = create_app()

    status, body = app.handle("GET", "/ready")

    assert status == 200
    assert body["status"] == "ready"
