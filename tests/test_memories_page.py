from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_page_returns_a_slice_and_total():
    api = create_app()
    token = api.auth.issue("alice")

    for freq in (12345.0, 23456.0, 34567.0):
        api.handle(
            "POST",
            "/tenants/alice/learn",
            {"audio_freq": freq, "image": IMAGE, "label": "x"},
            token=token,
        )

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/page",
        {"limit": 2, "offset": 1},
        token=token,
    )

    assert status == 200
    assert body["total"] == 3
    assert body["limit"] == 2
    assert body["offset"] == 1
    assert len(body["memories"]) == 2


def test_page_rejects_a_bad_limit():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/page",
        {"limit": 0},
        token=token,
    )

    assert status == 400
