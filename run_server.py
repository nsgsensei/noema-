from noema.core.app import create_app
from noema.core.config import Config
from noema.core.http_server import make_server
from noema.core.ratelimit import TenantRateLimiter


def main():
    config = Config.from_env()

    limiter = None
    if config.rate_limit_capacity is not None:
        limiter = TenantRateLimiter(
            capacity=config.rate_limit_capacity,
            refill_per_second=config.rate_limit_refill,
        )

    app = create_app(
        with_auth=config.with_auth,
        with_usage=config.with_usage,
        limiter=limiter,
    )
    server = make_server(
        app,
        host=config.host,
        port=config.port,
        max_body_bytes=config.max_body_bytes,
    )

    print(f"noema listening on http://{config.host}:{config.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
