import hashlib, json, os
from typing import List, Optional
import psycopg
from psycopg.rows import dict_row

_conn = None

def get_conn():
    global _conn
    if _conn is None or _conn.closed:
        url = os.environ.get("DATABASE_URL")
        if not url:
            raise RuntimeError("DATABASE_URL is not set")
        _conn = psycopg.connect(url, row_factory=dict_row, autocommit=True)
    return _conn

def _hash(token):
    return hashlib.sha256(token.encode()).hexdigest()

def ensure_tenant(tenant_id):
    with get_conn().cursor() as cur:
        cur.execute("INSERT INTO tenants (tenant_id) VALUES (%s) ON CONFLICT DO NOTHING", (tenant_id,))

def tenant_exists(tenant_id):
    with get_conn().cursor() as cur:
        cur.execute("SELECT 1 FROM tenants WHERE tenant_id = %s", (tenant_id,))
        return cur.fetchone() is not None

def list_tenants():
    with get_conn().cursor() as cur:
        cur.execute("SELECT tenant_id FROM tenants ORDER BY created_at")
        return [r["tenant_id"] for r in cur.fetchall()]

def delete_tenant(tenant_id):
    with get_conn().cursor() as cur:
        cur.execute("DELETE FROM tenants WHERE tenant_id = %s", (tenant_id,))
        return cur.rowcount > 0

def issue_token(tenant_id, token):
    with get_conn().cursor() as cur:
        cur.execute("INSERT INTO tokens (token_hash, tenant_id) VALUES (%s, %s)", (_hash(token), tenant_id))

def verify_token(token):
    with get_conn().cursor() as cur:
        cur.execute("SELECT tenant_id FROM tokens WHERE token_hash = %s", (_hash(token),))
        row = cur.fetchone()
        return row["tenant_id"] if row else None

def revoke_token(token):
    with get_conn().cursor() as cur:
        cur.execute("DELETE FROM tokens WHERE token_hash = %s", (_hash(token),))
        return cur.rowcount > 0

def revoke_tenant_tokens(tenant_id):
    with get_conn().cursor() as cur:
        cur.execute("DELETE FROM tokens WHERE tenant_id = %s", (tenant_id,))
        return cur.rowcount

def token_count():
    with get_conn().cursor() as cur:
        cur.execute("SELECT count(*) AS n FROM tokens")
        return cur.fetchone()["n"]

def _encode_channels(channels):
    """Turn EncodedSignal objects into plain JSON-safe dicts."""
    out = {}
    for name, value in channels.items():
        if hasattr(value, "bands"):
            out[name] = {
                "bands": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in value.bands.items()},
                "sample_rate": getattr(value, "sample_rate", None),
            }
        else:
            out[name] = value
    return out


def _decode_channels(channels):
    """Rebuild plain channel dicts with band keys as the original tuples."""
    from .encoders import EncodedSignal

    out = {}
    for name, value in channels.items():
        if isinstance(value, dict) and "bands" in value:
            bands = {}
            for key, v in value["bands"].items():
                kind, band, ch = key.split("|")
                bands[(kind, int(band), int(ch))] = v
            out[name] = EncodedSignal(bands=bands, sample_rate=value.get("sample_rate"))
        else:
            out[name] = value
    return out


def append_journal(tenant_id, channels, label=""):
    with get_conn().cursor() as cur:
        cur.execute(
            "INSERT INTO journal (tenant_id, action, channels, label) VALUES (%s, 'learn', %s, %s)",
            (tenant_id, json.dumps(_encode_channels(channels)), label),
        )

def journal_for(tenant_id):
    with get_conn().cursor() as cur:
        cur.execute("SELECT action, channels, label FROM journal WHERE tenant_id = %s ORDER BY id", (tenant_id,))
        return [{"action": r["action"], "channels": r["channels"], "label": r["label"]} for r in cur.fetchall()]

def journal_tenants():
    with get_conn().cursor() as cur:
        cur.execute("SELECT DISTINCT tenant_id FROM journal")
        return [r["tenant_id"] for r in cur.fetchall()]

def record_audit(tenant_id, action, detail=""):
    with get_conn().cursor() as cur:
        cur.execute("INSERT INTO audit (tenant_id, action, detail) VALUES (%s, %s, %s)", (tenant_id, action, detail))

def audit_entries(tenant_id, limit=50, action=""):
    with get_conn().cursor() as cur:
        if action:
            cur.execute("SELECT action, detail, created_at FROM audit WHERE tenant_id = %s AND action = %s ORDER BY id DESC LIMIT %s", (tenant_id, action, limit))
        else:
            cur.execute("SELECT action, detail, created_at FROM audit WHERE tenant_id = %s ORDER BY id DESC LIMIT %s", (tenant_id, limit))
        return [{"action": r["action"], "detail": r["detail"], "at": r["created_at"].isoformat()} for r in cur.fetchall()]
