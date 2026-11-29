import secrets
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class TenantAuth:
    """Issues and verifies opaque API keys for tenants."""

    _keys: Dict[str, str] = field(default_factory=dict)

    def issue(self, tenant_id: str) -> str:
        if not tenant_id:
            raise ValueError("tenant_id must not be empty")

        token = secrets.token_urlsafe(24)
        self._keys[token] = tenant_id
        return token

    def verify(self, token: str) -> Optional[str]:
        return self._keys.get(token)


    def rotate(self, token: str) -> Optional[str]:
        tenant_id = self.verify(token)
        if tenant_id is None:
            return None
        self.revoke(token)
        return self.issue(tenant_id)

    def revoke(self, token: str) -> bool:
        return self._keys.pop(token, None) is not None

    def revoke_tenant(self, tenant_id: str) -> int:
        tokens = [token for token, owner in self._keys.items() if owner == tenant_id]
        for token in tokens:
            del self._keys[token]
        return len(tokens)

    def key_count(self) -> int:
        return len(self._keys)
