from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_search_filters_by_label():
    api = create_app()
    token = api.auth.issue("alice")

    for freq, label in ((12345.0, "cat"), (23456.0, "dog")):
        api.handle(
            "POST",
            "/tenants/alice/learn",
            {"audio_freq": freq, "image": IMAGE, "label": label},
            token=token,
        )

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/search",
        {"label": "ca"},
        token=token,
    )

    assert status == 200
    assert len(body["memories"]) == 1
    assert body["memories"][0]["label"] == "cat"


def test_search_requires_a_token():
    api = create_app()

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/search",
        {"label": "cat"},
    )

    assert status == 401
