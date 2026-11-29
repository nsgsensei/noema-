import demo_concepts as d
from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def make_api():
    return create_app()


def test_learn_and_recall_over_the_api():
    api = make_api()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/learn",
        {"audio_freq": 500.0, "image": IMAGE, "label": "magenta"},
        token=token,
    )

    assert status == 201
    assert body["tenant_id"] == "alice"

    status, body = api.handle(
        "POST",
        "/tenants/alice/recall",
        token=token,
    )

    assert status == 200
    assert body["recall_accuracy"] == 1.0


def test_learn_requires_a_token():
    api = make_api()

    status, body = api.handle(
        "POST",
        "/tenants/alice/learn",
        {"audio_freq": 500.0, "image": IMAGE},
    )

    assert status == 401


def test_learn_rejects_a_bad_payload():
    api = make_api()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/learn",
        {"image": IMAGE},
        token=token,
    )

    assert status == 400
    assert "invalid payload" in body["error"]


def test_recall_requires_a_token():
    api = make_api()

    status, body = api.handle("POST", "/tenants/alice/recall")

    assert status == 401
