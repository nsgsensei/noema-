from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_batch_learn_returns_all_concept_ids():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/learn_batch",
        {
            "memories": [
                {"audio_freq": 500.0, "image": IMAGE, "label": "magenta"},
                {"audio_freq": 300.0, "image": IMAGE, "label": "purple"},
            ]
        },
        token=token,
    )

    assert status == 201
    assert len(body["concept_ids"]) == 2


def test_batch_learn_rejects_an_empty_list():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle(
        "POST",
        "/tenants/alice/learn_batch",
        {"memories": []},
        token=token,
    )

    assert status == 400
