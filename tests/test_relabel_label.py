from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_relabel_label_updates_only_matching_memories():
    api = create_app()
    token = api.auth.issue("alice")

    for freq, label in ((12345.0, "cat"), (23456.0, "dog"), (34567.0, "cat")):
        api.handle(
            "POST",
            "/tenants/alice/learn",
            {"audio_freq": freq, "image": IMAGE, "label": label},
            token=token,
        )

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/relabel_label",
        {"from": "cat", "to": "feline"},
        token=token,
    )

    assert status == 200
    assert body["updated"] == 2

    status, body = api.handle("GET", "/tenants/alice/memories", token=token)
    labels = [item["label"] for item in body["memories"]]
    assert labels == ["feline", "dog", "feline"]


def test_relabel_label_requires_both_labels():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/memories/relabel_label",
        {"from": "cat"},
        token=token,
    )

    assert status == 400
