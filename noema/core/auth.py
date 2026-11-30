import secrets
from dataclasses import dataclass
from . import storage

@dataclass
class TenantAuth:
    def issue(self, tenant_id):
        if not tenant_id:
            raise ValueError("tenant_id must not be empty")
        token = secrets.token_urlsafe(24)
        storage.issue_token(tenant_id, token)
        return token

    def verify(self, token):
        return storage.verify_token(token)

    def rotate(self, token):
        tenant_id = self.verify(token)
        if tenant_id is None:
            return None
        self.revoke(token)
        return self.issue(tenant_id)

    def revoke(self, token):
        return storage.revoke_token(token)

    def revoke_tenant(self, tenant_id):
        return storage.revoke_tenant_tokens(tenant_id)

    def key_count(self):
        return storage.token_count()
