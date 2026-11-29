from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_batch_forget_removes_all_listed_memories():
    api = create_app()
    token = api.auth.issue("alice")

    for freq in (12345.0, 23456.0):
        api.handle(
            "POST",
            "/tenants/alice/learn",
            {"audio_freq": freq, "image": IMAGE, "label": "x"},
            token=token,
        )

    status, body = api.handle("GET", "/tenants/alice/memories", token=token)
    indices = [item["index"] for item in body["memories"]]
    assert len(indices) == 2

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/forget_batch",
        {"indices": indices},
        token=token,
    )

    assert status == 200
    assert body["deleted"] == 2

    status, body = api.handle("GET", "/tenants/alice/memories", token=token)
    assert body["memories"] == []


def test_batch_forget_rejects_an_empty_list():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/forget_batch",
        {"indices": []},
        token=token,
    )

    assert status == 400
