from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]
LONG = "x" * 101


def test_import_rejects_a_long_label():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/import",
        {"memories": [{"audio_freq": 12345.0, "image": IMAGE, "label": LONG}]},
        token=token,
    )

    assert status == 400

    status, body = api.handle("GET", "/tenants/alice/memories", token=token)
    assert body["memories"] == []


def test_relabel_label_rejects_a_long_label():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/relabel_label",
        {"from": "cat", "to": LONG},
        token=token,
    )

    assert status == 400
