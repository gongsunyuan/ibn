import math
import sys
import threading
from collections import deque
from datetime import UTC, datetime, timedelta

import pytest

from ibn.pool import Pool
from ibn.source import SLA, InsufficientError, Source, TenantQuotaExceededError
from ibn.user import UserRequest

DURATION = timedelta(seconds=5)
BEGIN = datetime.now(UTC)
TENANT_ID = "tenant1"


def test_pool():
    """A fresh pool starts at its full upper limit."""
    pool = Pool(1.0, 1, 1.0, 1.0)
    assert pool.current_source == Source(1.0, 1, 1.0, 1.0)


def test_pool_allocate():
    """Allocating reduces the remaining capacity."""
    pool = Pool(10.0, 10, 10.0, 10.0)
    requirement = Source(5.0, 5, 5.0, 5.0)
    pool.allocate(UserRequest(DURATION, BEGIN, requirement, TENANT_ID))
    assert pool.current_source == Source(5.0, 5, 5.0, 5.0)


def test_pool_allocate_insufficient():
    """Allocating beyond capacity raises InsufficientError without queueing."""
    pool = Pool(5.0, 5, 5.0, 5.0)
    requirement = Source(10.0, 10, 10.0, 10.0)
    with pytest.raises(InsufficientError):
        pool.allocate(UserRequest(DURATION, BEGIN, requirement, TENANT_ID))
    assert pool.request_queue == deque()


def test_pool_allocate_queue():
    """Allocated requests are appended to the queue."""
    pool = Pool(10.0, 10, 10.0, 10.0)
    requirement = Source(4.0, 4, 4.0, 4.0)
    user_request = UserRequest(DURATION, BEGIN, requirement, TENANT_ID)
    pool.allocate(user_request)
    assert pool.request_queue == deque([user_request])


def test_pool_run_once_releases_expired():
    """Expired requests are released and their capacity restored."""
    pool = Pool(10.0, 10, 10.0, 10.0)
    requirement = Source(4.0, 4, 4.0, 4.0)
    request = UserRequest(
        timedelta(seconds=1),
        datetime.now(UTC) - timedelta(seconds=5),
        requirement,
        TENANT_ID,
    )
    pool.allocate(request)
    assert pool.current_source == Source(6.0, 6, 6.0, 6.0)
    pool.run_once()
    assert pool.current_source == Source(10.0, 10, 10.0, 10.0)
    assert pool.request_queue == deque()


def test_pool_run_once_keeps_pending():
    """Pending requests are kept and their capacity stays held."""
    pool = Pool(10.0, 10, 10.0, 10.0)
    requirement = Source(4.0, 4, 4.0, 4.0)
    request = UserRequest(
        timedelta(seconds=1),
        datetime.now(UTC) + timedelta(seconds=5),
        requirement,
        TENANT_ID,
    )
    pool.allocate(request)
    pool.run_once()
    assert pool.current_source == Source(6.0, 6, 6.0, 6.0)
    assert pool.request_queue == deque([request])


def test_utilization_idle():
    """An idle pool reports zero utilization across all dimensions."""
    pool = Pool(10.0, 10, 10.0, 10.0)
    assert pool.utilization() == {
        "memory": 0.0,
        "cpu_num": 0.0,
        "network_bandwidth": 0.0,
        "hardware_bandwidth": 0.0,
    }


def test_utilization_after_allocate():
    """Utilization reflects the fraction of allocated capacity."""
    pool = Pool(10.0, 10, 10.0, 10.0)
    pool.allocate(UserRequest(DURATION, BEGIN, Source(5.0, 5, 5.0, 5.0), TENANT_ID))
    assert pool.utilization() == {
        "memory": 0.5,
        "cpu_num": 0.5,
        "network_bandwidth": 0.5,
        "hardware_bandwidth": 0.5,
    }


def test_current_sla_idle():
    """An idle pool reports the base SLA values."""
    pool = Pool(10.0, 10, 10.0, 10.0)
    assert pool.current_sla == SLA(1.0, 1.0)


def test_current_sla_after_allocate():
    """Utilization drives latency up and reliability down linearly."""
    pool = Pool(10.0, 10, 10.0, 10.0)
    pool.allocate(UserRequest(DURATION, BEGIN, Source(5.0, 5, 5.0, 5.0), TENANT_ID))
    sla = pool.current_sla
    assert math.isclose(sla.latency_ms, 6.0)
    assert math.isclose(sla.reliability, 0.95)


def test_current_sla_clamp():
    """Reliability is clamped at zero under full utilization."""
    pool = Pool(10.0, 10, 10.0, 10.0, base_reliability=0.05, reliability_slope=0.1)
    pool.allocate(UserRequest(DURATION, BEGIN, Source(10.0, 10, 10.0, 10.0), TENANT_ID))
    assert pool.current_sla.reliability == 0.0


def test_allocate_within_tenant_quota():
    """A request within the tenant quota is accepted."""
    pool = Pool(
        10.0,
        10,
        10.0,
        10.0,
        tenant_quotas={"t1": Source(5.0, 5, 5.0, 5.0)},
    )
    pool.allocate(UserRequest(DURATION, BEGIN, Source(3.0, 3, 3.0, 3.0), "t1"))
    assert pool.current_source == Source(7.0, 7, 7.0, 7.0)


def test_allocate_exceeds_tenant_quota():
    """A request exceeding the tenant quota raises TenantQuotaExceededError."""
    pool = Pool(
        10.0,
        10,
        10.0,
        10.0,
        tenant_quotas={"t1": Source(5.0, 5, 5.0, 5.0)},
    )
    with pytest.raises(TenantQuotaExceededError):
        pool.allocate(UserRequest(DURATION, BEGIN, Source(6.0, 6, 6.0, 6.0), "t1"))


def test_tenant_usage_tracked():
    """Tenant usage is recorded after allocation."""
    pool = Pool(
        10.0,
        10,
        10.0,
        10.0,
        tenant_quotas={"t1": Source(10.0, 10, 10.0, 10.0)},
    )
    pool.allocate(UserRequest(DURATION, BEGIN, Source(4.0, 4, 4.0, 4.0), "t1"))
    assert pool.tenant_usage["t1"] == Source(4.0, 4, 4.0, 4.0)


def test_tenant_quota_cumulative():
    """Cumulative allocations count against the same quota."""
    pool = Pool(
        10.0,
        10,
        10.0,
        10.0,
        tenant_quotas={"t1": Source(5.0, 5, 5.0, 5.0)},
    )
    pool.allocate(UserRequest(DURATION, BEGIN, Source(3.0, 3, 3.0, 3.0), "t1"))
    with pytest.raises(TenantQuotaExceededError):
        pool.allocate(UserRequest(DURATION, BEGIN, Source(3.0, 3, 3.0, 3.0), "t1"))


def test_release_restores_tenant_usage():
    """Releasing expired requests restores the tenant's usage."""
    pool = Pool(
        10.0,
        10,
        10.0,
        10.0,
        tenant_quotas={"t1": Source(10.0, 10, 10.0, 10.0)},
    )
    request = UserRequest(
        timedelta(seconds=1),
        datetime.now(UTC) - timedelta(seconds=5),
        Source(4.0, 4, 4.0, 4.0),
        "t1",
    )
    pool.allocate(request)
    assert pool.tenant_usage["t1"] == Source(4.0, 4, 4.0, 4.0)
    pool.run_once()
    assert pool.tenant_usage["t1"] == Source(0.0, 0, 0.0, 0.0)


def test_tenant_usage_isolated():
    """Tenant usage is tracked independently per tenant."""
    pool = Pool(
        10.0,
        10,
        10.0,
        10.0,
        tenant_quotas={
            "t1": Source(5.0, 5, 5.0, 5.0),
            "t2": Source(5.0, 5, 5.0, 5.0),
        },
    )
    pool.allocate(UserRequest(DURATION, BEGIN, Source(4.0, 4, 4.0, 4.0), "t1"))
    pool.allocate(UserRequest(DURATION, BEGIN, Source(2.0, 2, 2.0, 2.0), "t2"))
    assert pool.tenant_usage["t1"] == Source(4.0, 4, 4.0, 4.0)
    assert pool.tenant_usage["t2"] == Source(2.0, 2, 2.0, 2.0)


def test_tenant_view():
    """tenant_view reports a tenant's usage and quota."""
    pool = Pool(
        10.0,
        10,
        10.0,
        10.0,
        tenant_quotas={"t1": Source(5.0, 5, 5.0, 5.0)},
    )
    pool.allocate(UserRequest(DURATION, BEGIN, Source(3.0, 3, 3.0, 3.0), "t1"))
    view = pool.tenant_view("t1")
    assert view["usage"] == Source(3.0, 3, 3.0, 3.0)
    assert view["quota"] == Source(5.0, 5, 5.0, 5.0)


def test_tenant_view_unknown():
    """An unknown tenant reports zero usage and no quota."""
    pool = Pool(10.0, 10, 10.0, 10.0)
    view = pool.tenant_view("t2")
    assert view["usage"] == Source(0.0, 0, 0.0, 0.0)
    assert view["quota"] is None


def test_set_tenant_quota():
    """set_tenant_quota sets a quota that is then enforced."""
    pool = Pool(10.0, 10, 10.0, 10.0)
    pool.set_tenant_quota("t1", Source(5.0, 5, 5.0, 5.0))
    assert pool.tenant_quotas["t1"] == Source(5.0, 5, 5.0, 5.0)
    with pytest.raises(TenantQuotaExceededError):
        pool.allocate(UserRequest(DURATION, BEGIN, Source(6.0, 6, 6.0, 6.0), "t1"))


def test_concurrent_allocate():
    """Concurrent allocations are serialized without lost updates."""
    n_threads = 50
    per_thread = 50
    pool = Pool(10000.0, 10000, 10000.0, 10000.0)
    barrier = threading.Barrier(n_threads)
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:

        def worker(tid: int) -> None:
            _ = barrier.wait()
            for _ in range(per_thread):
                pool.allocate(
                    UserRequest(DURATION, BEGIN, Source(1.0, 1, 1.0, 1.0), f"t{tid}")
                )

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(old_interval)

    total = n_threads * per_thread
    assert pool.current_source == Source(
        10000.0 - total,
        10000 - total,
        10000.0 - total,
        10000.0 - total,
    )
    assert len(pool.request_queue) == total
