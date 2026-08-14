from datetime import UTC, datetime, timedelta

from ibn.source import Source
from ibn.user import Tenant, UserRequest


def test_tenant():
    """A Tenant holds its id and quota."""
    tenant = Tenant("tenant1", Source(10.0, 10, 10.0, 10.0))
    assert tenant.tenant_id == "tenant1"
    assert tenant.quota == Source(10.0, 10, 10.0, 10.0)


def test_user_request_tenant_id():
    """A UserRequest carries the issuing tenant's id."""
    now = datetime.now(tz=UTC)
    delta = timedelta(seconds=5)
    requirement = Source(1.0, 1, 1.0, 1.0)
    request = UserRequest(delta, now, requirement, "tenant1")
    assert request.tenant_id == "tenant1"
