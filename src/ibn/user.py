from dataclasses import dataclass
from datetime import datetime, timedelta

from .source import Source


@dataclass
class Request:
    """A resource request with a validity window and a requirement.

    Attributes:
        duration: How long the allocated resources are held.
        start_time: When the request takes effect (UTC).
        requirement: The resource capacity being requested.
    """

    duration: timedelta
    start_time: datetime
    requirement: Source


@dataclass
class Tenant:
    """A tenant identity together with its per-tenant resource quota.

    Attributes:
        tenant_id: Unique identifier for the tenant.
        quota: Maximum aggregate capacity the tenant may hold at once.
    """

    tenant_id: str
    quota: Source


@dataclass
class UserRequest(Request):
    """A request bound to a specific tenant.

    Attributes:
        tenant_id: Identifier of the tenant that issued the request.
    """

    tenant_id: str
