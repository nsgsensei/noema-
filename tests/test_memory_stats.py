from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_stats_reports_counts_and_labels():
    api = create_app()
    token = api.auth.issue("alice")

    for freq, label in ((12345.0, "cat"), (23456.0, "dog"), (34567.0, "cat")):
        api.handle(
            "POST",
            "/tenants/alice/learn",
            {"audio_freq": freq, "image": IMAGE, "label": label},
            token=token,
        )

    status, body = api.handle("GET", "/tenants/alice/memory_stats", token=token)

    assert status == 200
    assert body["private"] == 3
    assert body["total"] == body["base"] + 3
    assert body["labels"]["cat"] == 2
    assert body["labels"]["dog"] == 1


def test_stats_requires_a_token():
    api = create_app()

    status, body = api.handle("GET", "/tenants/alice/memory_stats")

    assert status == 401
