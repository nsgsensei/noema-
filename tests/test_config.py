import os

from noema.core.config import Config


def test_defaults():
    for key in list(os.environ):
        if key.startswith("NOEMA_"):
            del os.environ[key]

    config = Config.from_env()

    assert config.host == "127.0.0.1"
    assert config.port == 8000
    assert config.with_auth is True
    assert config.with_usage is True
    assert config.rate_limit_capacity is None
    assert config.rate_limit_refill is None
    assert config.max_body_bytes == 1_048_576


def test_environment_overrides():
    os.environ["NOEMA_HOST"] = "0.0.0.0"
    os.environ["NOEMA_PORT"] = "9000"
    os.environ["NOEMA_AUTH"] = "false"
    os.environ["NOEMA_USAGE"] = "no"
    os.environ["NOEMA_RATE_CAPACITY"] = "10"
    os.environ["NOEMA_RATE_REFILL"] = "2.5"
    os.environ["NOEMA_MAX_BODY"] = "2048"

    try:
        config = Config.from_env()
    finally:
        for key in [
            "NOEMA_HOST",
            "NOEMA_PORT",
            "NOEMA_AUTH",
            "NOEMA_USAGE",
            "NOEMA_RATE_CAPACITY",
            "NOEMA_RATE_REFILL",
            "NOEMA_MAX_BODY",
        ]:
            os.environ.pop(key, None)

    assert config.host == "0.0.0.0"
    assert config.port == 9000
    assert config.with_auth is False
    assert config.with_usage is False
    assert config.rate_limit_capacity == 10
    assert config.rate_limit_refill == 2.5
    assert config.max_body_bytes == 2048


def test_invalid_port_is_rejected():
    os.environ["NOEMA_PORT"] = "70000"
    try:
        try:
            Config.from_env()
        except ValueError:
            pass
        else:
            raise AssertionError("an invalid port should be rejected")
    finally:
        os.environ.pop("NOEMA_PORT", None)


def test_rate_limit_needs_both_values():
    os.environ["NOEMA_RATE_CAPACITY"] = "10"
    try:
        try:
            Config.from_env()
        except ValueError:
            pass
        else:
            raise AssertionError("a missing refill rate should be rejected")
    finally:
        os.environ.pop("NOEMA_RATE_CAPACITY", None)


def test_invalid_body_size_is_rejected():
    os.environ["NOEMA_MAX_BODY"] = "0"
    try:
        try:
            Config.from_env()
        except ValueError:
            pass
        else:
            raise AssertionError("a zero body size should be rejected")
    finally:
        os.environ.pop("NOEMA_MAX_BODY", None)
