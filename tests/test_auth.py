from noema.core.auth import TenantAuth


def test_issue_and_verify_a_token():
    auth = TenantAuth()

    token = auth.issue("alice")

    assert auth.verify(token) == "alice"


def test_an_unknown_token_returns_none():
    auth = TenantAuth()

    assert auth.verify("not-a-real-token") is None


def test_revoke_stops_the_token_working():
    auth = TenantAuth()
    token = auth.issue("alice")

    assert auth.revoke(token) is True
    assert auth.verify(token) is None


def test_revoking_an_unknown_token_returns_false():
    auth = TenantAuth()

    assert auth.revoke("missing") is False


def test_each_issue_returns_a_unique_token():
    auth = TenantAuth()

    first = auth.issue("alice")
    second = auth.issue("alice")

    assert first != second
    assert auth.verify(first) == "alice"
    assert auth.verify(second) == "alice"


def test_revoke_tenant_removes_all_its_tokens():
    auth = TenantAuth()
    alice_one = auth.issue("alice")
    alice_two = auth.issue("alice")
    bob = auth.issue("bob")

    removed = auth.revoke_tenant("alice")

    assert removed == 2
    assert auth.verify(alice_one) is None
    assert auth.verify(alice_two) is None
    assert auth.verify(bob) == "bob"


def test_an_empty_tenant_id_is_rejected():
    auth = TenantAuth()

    try:
        auth.issue("")
    except ValueError:
        pass
    else:
        raise AssertionError("an empty tenant id should be rejected")


def test_key_count_tracks_issued_tokens():
    auth = TenantAuth()

    auth.issue("alice")
    auth.issue("bob")

    assert auth.key_count() == 2
