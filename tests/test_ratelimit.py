from noema.core.ratelimit import TenantRateLimiter


def test_a_tenant_can_spend_its_burst():
    limiter = TenantRateLimiter(capacity=3, refill_per_second=1.0)

    assert limiter.allow("alice", now=0.0) is True
    assert limiter.allow("alice", now=0.0) is True
    assert limiter.allow("alice", now=0.0) is True
    assert limiter.allow("alice", now=0.0) is False


def test_the_bucket_refills_over_time():
    limiter = TenantRateLimiter(capacity=1, refill_per_second=1.0)

    assert limiter.allow("alice", now=0.0) is True
    assert limiter.allow("alice", now=0.5) is False
    assert limiter.allow("alice", now=1.0) is True


def test_tenants_have_separate_buckets():
    limiter = TenantRateLimiter(capacity=1, refill_per_second=1.0)

    assert limiter.allow("alice", now=0.0) is True
    assert limiter.allow("alice", now=0.0) is False
    assert limiter.allow("bob", now=0.0) is True


def test_remaining_reports_the_current_tokens():
    limiter = TenantRateLimiter(capacity=2, refill_per_second=1.0)

    limiter.allow("alice", now=0.0)

    assert limiter.remaining("alice", now=0.0) == 1.0
    assert limiter.remaining("alice", now=0.5) == 1.5


def test_reset_restores_the_burst():
    limiter = TenantRateLimiter(capacity=1, refill_per_second=1.0)

    limiter.allow("alice", now=0.0)
    assert limiter.allow("alice", now=0.0) is False

    limiter.reset("alice")

    assert limiter.allow("alice", now=0.0) is True


def test_an_empty_tenant_id_is_rejected():
    limiter = TenantRateLimiter(capacity=1, refill_per_second=1.0)

    try:
        limiter.allow("")
    except ValueError:
        pass
    else:
        raise AssertionError("an empty tenant id should be rejected")


def test_invalid_parameters_are_rejected():
    for capacity, rate in [(0, 1.0), (1, 0.0), (-1, 1.0)]:
        try:
            TenantRateLimiter(capacity=capacity, refill_per_second=rate)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid parameters should be rejected")
