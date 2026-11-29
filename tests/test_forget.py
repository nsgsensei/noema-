from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_forget_removes_a_private_memory():
    api = create_app()
    token = api.auth.issue("alice")

    api.handle(
        "POST",
        "/tenants/alice/learn",
        {"audio_freq": 12345.0, "image": IMAGE, "label": "magenta"},
        token=token,
    )

    status, body = api.handle("GET", "/tenants/alice/memories", token=token)
    assert status == 200
    assert len(body["memories"]) == 1

    index = body["memories"][0]["index"]
    status, body = api.handle(
        "DELETE",
        f"/tenants/alice/memories/{index}",
        token=token,
    )
    assert status == 200
    assert body["deleted"] == index

    status, body = api.handle("GET", "/tenants/alice/memories", token=token)
    assert body["memories"] == []


def test_forget_rejects_a_bad_index():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "DELETE",
        "/tenants/alice/memories/not-a-number",
        token=token,
    )

    assert status == 400
