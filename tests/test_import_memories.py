from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_import_learns_each_memory():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/import",
        {
            "memories": [
                {"audio_freq": 12345.0, "image": IMAGE, "label": "cat"},
                {"audio_freq": 23456.0, "image": IMAGE, "label": "dog"},
            ]
        },
        token=token,
    )

    assert status == 201
    assert body["imported"] == 2
    assert len(body["indices"]) == 2

    status, body = api.handle("GET", "/tenants/alice/memories", token=token)
    labels = [item["label"] for item in body["memories"]]
    assert labels == ["cat", "dog"]


def test_import_rejects_an_empty_list():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/import",
        {"memories": []},
        token=token,
    )

    assert status == 400
