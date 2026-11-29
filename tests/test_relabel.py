from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_relabel_updates_the_label():
    api = create_app()
    token = api.auth.issue("alice")

    api.handle(
        "POST",
        "/tenants/alice/learn",
        {"audio_freq": 12345.0, "image": IMAGE, "label": "old"},
        token=token,
    )

    status, body = api.handle("GET", "/tenants/alice/memories", token=token)
    index = body["memories"][0]["index"]

    status, body = api.handle(
        "POST",
        f"/tenants/alice/memories/{index}/label",
        {"label": "new"},
        token=token,
    )

    assert status == 200
    assert body["label"] == "new"

    status, body = api.handle("GET", "/tenants/alice/memories", token=token)
    assert body["memories"][0]["label"] == "new"


def test_relabel_rejects_a_bad_index():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/nope/label",
        {"label": "new"},
        token=token,
    )

    assert status == 400
