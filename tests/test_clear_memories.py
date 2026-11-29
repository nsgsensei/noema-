from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_clear_removes_every_private_memory():
    api = create_app()
    token = api.auth.issue("alice")

    for freq in (12345.0, 23456.0):
        api.handle(
            "POST",
            "/tenants/alice/learn",
            {"audio_freq": freq, "image": IMAGE, "label": "x"},
            token=token,
        )

    status, body = api.handle("DELETE", "/tenants/alice/memories", token=token)

    assert status == 200
    assert body["deleted"] == 2

    status, body = api.handle("GET", "/tenants/alice/memories", token=token)
    assert body["memories"] == []


def test_clear_requires_a_token():
    api = create_app()

    status, body = api.handle("DELETE", "/tenants/alice/memories")

    assert status == 401
