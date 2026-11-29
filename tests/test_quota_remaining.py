from noema.core.app import create_app

IMAGE = [[[1, 0, 1] for _ in range(8)] for _ in range(8)]


def test_quota_remaining_tracks_usage():
    api = create_app()
    token = api.auth.issue("alice")

    status, body = api.handle("GET", "/tenants/alice/quota", token=token)
    assert status == 200
    assert body["used"] == 0
    assert "remaining" in body

    api.handle(
        "POST",
        "/tenants/alice/learn",
        {"audio_freq": 12345.0, "image": IMAGE, "label": "cat"},
        token=token,
    )

    status, body = api.handle("GET", "/tenants/alice/quota", token=token)
    assert body["used"] == 1
    if body["limit"] is not None:
        assert body["remaining"] == body["limit"] - 1
