import os
from typing import Optional

import demo_concepts as d
from .replay import replay_all
from noema.core.api import TenantAPI
from noema.core.audit import AuditLog
from noema.core.auth import TenantAuth
from noema.core.encoders import AudioEncoder, ImageEncoder
from noema.core.network import build_network, learn_experience
from noema.core.ratelimit import TenantRateLimiter
from noema.core.service import TenantService
from noema.core.shared import SharedBase
from noema.core.tenants import TenantRegistry
from noema.core.usage import UsageMeter


def build_demo_base() -> SharedBase:
    audio = AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32)
    image = ImageEncoder(8, 8)

    network = build_network(competition=True)
    for name, freq, picture in d.WORLD:
        learn_experience(
            network,
            {"audio": audio.encode(d.tone(freq)), "image": image.encode(picture)},
            name,
        )
    return SharedBase(network)


def create_app(
    with_auth: bool = True,
    with_usage: bool = True,
    limiter: Optional[TenantRateLimiter] = None,
    audit_path: Optional[str] = None,
) -> TenantAPI:
    base = build_demo_base()
    auth = TenantAuth() if with_auth else None
    usage = UsageMeter() if with_usage else None
    resolved_audit = audit_path or os.environ.get("NOEMA_AUDIT_PATH")
    audit = AuditLog(resolved_audit) if resolved_audit else None

    service = TenantService(
        TenantRegistry(base),
        auth=auth,
        usage=usage,
        limiter=limiter,
        audit=audit,
    )
    replay_all(service.registry)

    return TenantAPI(
        service,
        auth=auth,
        audio_encoder=AudioEncoder(d.SAMPLE_RATE, d.FRAME, 32),
        image_encoder=ImageEncoder(8, 8),
    )
