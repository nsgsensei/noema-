# Changelog

## v0.2.0

### Added
- Paginated private-memory listing.
- Label substring search.
- Bulk import from JSON.
- Batch delete by index and delete-by-label.
- Bulk relabel by label.
- Clear-all memories for a tenant.
- Memory statistics with label counts.
- Quota response now includes `remaining`.
- Tenant-scoped audit log with action filtering and per-tenant clearing.
- `/health` reports whether audit logging is enabled.
- `docs/API.md` endpoint reference.
- `scripts/run_all_tests.sh` and `scripts/run_all_verbose.py`.

### Changed
- Label inputs are capped at 100 characters.
- `forget_batch` rejects non-integer indices with a 400 instead of raising.
