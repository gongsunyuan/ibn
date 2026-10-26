from ibn.pool import Allocation, TimelinePool
from ibn.resources import ResourceVector

CAP = ResourceVector(10.0, 10, 10.0, 10.0)
RES = ResourceVector(4.0, 4, 4.0, 4.0)


def alloc(task_id: str, start: float, end: float, resources: ResourceVector = RES):
    return Allocation(task_id, start, end, resources)


def test_usage_at_sums_active_allocations():
    """Usage sums the allocations active at the query time."""
    pool = TimelinePool(CAP)
    pool.register(alloc("a", 0.0, 10.0))
    pool.register(alloc("b", 5.0, 15.0))
    assert pool.usage_at(2.0) == RES
    assert pool.usage_at(7.0) == RES + RES
    assert pool.usage_at(12.0) == RES
    assert pool.usage_at(20.0) == ResourceVector()


def test_half_open_window_boundaries():
    """Windows are half-open: start inclusive, end exclusive."""
    pool = TimelinePool(CAP)
    pool.register(alloc("a", 0.0, 10.0))
    assert pool.usage_at(0.0) == RES
    assert pool.usage_at(10.0) == ResourceVector()


def test_utilization_fractions():
    """Utilization is reported per dimension as a fraction of capacity."""
    pool = TimelinePool(CAP)
    pool.register(alloc("a", 0.0, 10.0, ResourceVector(5.0, 5, 5.0, 5.0)))
    assert pool.utilization_at(1.0) == {
        "memory_gb": 0.5,
        "cpu_cores": 0.5,
        "bandwidth_gbps": 0.5,
        "disk_gb": 0.5,
    }


def test_overcommit_shows_above_one():
    """Registering unconditionally means overcommit shows up above 1.0."""
    pool = TimelinePool(CAP)
    pool.register(alloc("a", 0.0, 10.0, ResourceVector(6.0, 6, 6.0, 6.0)))
    pool.register(alloc("b", 0.0, 10.0, ResourceVector(6.0, 6, 6.0, 6.0)))
    assert pool.utilization_at(1.0)["cpu_cores"] == 1.2


def test_remaining_at_may_be_negative():
    """Remaining capacity goes negative when overcommitted."""
    pool = TimelinePool(CAP)
    pool.register(alloc("a", 0.0, 10.0, ResourceVector(12.0, 12, 12.0, 12.0)))
    assert pool.remaining_at(1.0) == ResourceVector(-2.0, -2, -2.0, -2.0)


def test_would_exceed_true_when_sum_over_capacity():
    """The passive query detects an overcommitting proposal."""
    pool = TimelinePool(CAP)
    pool.register(alloc("a", 0.0, 10.0))
    assert pool.would_exceed(0.0, 5.0, ResourceVector(7.0, 7, 7.0, 7.0))


def test_would_exceed_false_when_exact_fill():
    """Filling capacity exactly does not count as exceeding."""
    pool = TimelinePool(CAP)
    pool.register(alloc("a", 0.0, 10.0))
    assert not pool.would_exceed(0.0, 5.0, ResourceVector(6.0, 6, 6.0, 6.0))


def test_would_exceed_detects_conflict_inside_window():
    """A conflict starting inside the window is caught via boundary sweep."""
    pool = TimelinePool(CAP)
    pool.register(alloc("a", 5.0, 10.0))
    assert pool.would_exceed(0.0, 8.0, ResourceVector(7.0, 7, 7.0, 7.0))
    assert not pool.would_exceed(0.0, 5.0, ResourceVector(7.0, 7, 7.0, 7.0))


def test_would_exceed_ignores_touching_windows():
    """Half-open windows that merely touch do not conflict."""
    pool = TimelinePool(CAP)
    pool.register(alloc("a", 0.0, 10.0, ResourceVector(10.0, 10, 10.0, 10.0)))
    assert not pool.would_exceed(10.0, 20.0, RES)


def test_snapshot_future_allocations():
    """The snapshot lists active and upcoming allocations, ordered by start."""
    pool = TimelinePool(CAP)
    pool.register(alloc("past", 0.0, 5.0))
    pool.register(alloc("active", 0.0, 10.0))
    pool.register(alloc("upcoming", 12.0, 20.0))
    snap = pool.snapshot(now=6.0)
    assert [a.task_id for a in snap.future_allocations] == ["active", "upcoming"]
    assert snap.usage == RES
    assert snap.utilization["memory_gb"] == 0.4


def test_snapshot_horizon():
    """The horizon limits how far ahead upcoming allocations are listed."""
    pool = TimelinePool(CAP)
    pool.register(alloc("near", 8.0, 20.0))
    pool.register(alloc("far", 30.0, 40.0))
    snap = pool.snapshot(now=0.0, horizon=10.0)
    assert [a.task_id for a in snap.future_allocations] == ["near"]


def test_allocation_duration():
    """Allocation exposes its window length."""
    assert Allocation("a", 1.0, 4.0, RES).duration == 3.0
