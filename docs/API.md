# Tenant API

All tenant routes require a bearer token issued for that tenant.

## Memories

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/tenants/{id}/memories` | List private memories |
| POST | `/tenants/{id}/memories/page` | Paginate with `limit` and `offset` |
| POST | `/tenants/{id}/memories/search` | Filter by label substring |
| POST | `/tenants/{id}/memories/import` | Bulk import from JSON |
| POST | `/tenants/{id}/memories/forget_batch` | Delete by index list |
| POST | `/tenants/{id}/memories/forget_label` | Delete by exact label |
| POST | `/tenants/{id}/memories/relabel_label` | Rename by exact label |
| DELETE | `/tenants/{id}/memories` | Delete every private memory |

## Stats and quota

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/tenants/{id}/memory_stats` | Base, private, total, label counts |
| GET | `/tenants/{id}/quota` | Used, limit, remaining |

## Audit

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/tenants/{id}/audit` | Recent entries for this tenant |
| POST | `/tenants/{id}/audit/search` | Filter by `action` and `limit` |
| DELETE | `/tenants/{id}/audit` | Clear this tenant's entries |

Audit logging is off unless `create_app(audit_path=...)` is set or
`NOEMA_AUDIT_PATH` is exported.

## Health

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Status and whether audit is enabled |
| GET | `/ready` | Readiness check |
