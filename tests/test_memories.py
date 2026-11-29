from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_memories_lists_learned_items():
    api = create_app()
    token = api.auth.issue("alice")

    api.handle(
        "POST",
        "/tenants/alice/learn",
        {"audio_freq": 12345.0, "image": IMAGE, "label": "magenta"},
        token=token,
    )

    status, body = api.handle(
        "GET",
        "/tenants/alice/memories",
        token=token,
    )

    assert status == 200
    assert body["tenant_id"] == "alice"
    assert len(body["memories"]) >= 1


def test_memories_requires_a_token():
    api = create_app()

    status, body = api.handle("GET", "/tenants/alice/memories")

    assert status == 401
