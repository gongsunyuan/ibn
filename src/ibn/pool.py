from __future__ import annotations

from dataclasses import dataclass, fields

from .resources import ResourceVector


@dataclass(frozen=True)
class Allocation:
    """A resource reservation over a half-open time window ``[start, end)``.

    Attributes:
        task_id: Identifier of the task the allocation belongs to.
        start: Virtual start time in seconds.
        end: Virtual end time in seconds.
        resources: The reserved capacity.
    """

    task_id: str
    start: float
    end: float
    resources: ResourceVector

    @property
    def duration(self) -> float:
        return self.end - self.start

    def overlaps(self, start: float, end: float) -> bool:
        """Whether the window ``[start, end)`` intersects this allocation."""
        return start < self.end and self.start < end


@dataclass(frozen=True)
class PoolSnapshot:
    """A point-in-time view of the pool, meant to be consumed by the decision maker.

    Attributes:
        now: Current virtual time.
        capacity: Total pool capacity.
        usage: Aggregate usage active at ``now``.
        utilization: Per-dimension usage fraction at ``now``.
        future_allocations: Registered allocations still active or starting
            after ``now``, ordered by start time.
    """

    now: float
    capacity: ResourceVector
    usage: ResourceVector
    utilization: dict[str, float]
    future_allocations: tuple[Allocation, ...]


def _fraction(used: float, capacity: float) -> float:
    if capacity == 0:
        return 0.0 if used == 0 else float("inf")
    return used / capacity


class TimelinePool:
    """A resource pool tracked as a static timeline of registered allocations.

    Usage at any time is derived from the allocations active at that time.
    Registering an allocation is unconditional: overcommit is not blocked but
    shows up as utilization above 1.0.
    """

    def __init__(self, capacity: ResourceVector):
        self.capacity: ResourceVector = capacity
        self.allocations: list[Allocation] = []

    def register(self, allocation: Allocation) -> None:
        """Register an allocation unconditionally."""
        self.allocations.append(allocation)

    def usage_at(self, time: float) -> ResourceVector:
        """Sum the resources of all allocations active at ``time``."""
        usage = ResourceVector()
        for allocation in self.allocations:
            if allocation.start <= time < allocation.end:
                usage = usage + allocation.resources
        return usage

    def remaining_at(self, time: float) -> ResourceVector:
        """Capacity minus usage at ``time``; negative when overcommitted."""
        return self.capacity - self.usage_at(time)

    def utilization_at(self, time: float) -> dict[str, float]:
        """Per-dimension usage fraction at ``time``; above 1.0 signals overcommit."""
        usage = self.usage_at(time)
        return {
            f.name: _fraction(
                getattr(usage, f.name),  # pyright: ignore[reportAny]
                getattr(self.capacity, f.name),  # pyright: ignore[reportAny]
            )
            for f in fields(self.capacity)
        }

    def would_exceed(self, start: float, end: float, resources: ResourceVector) -> bool:
        """Passive query: would this reservation exceed capacity at any moment?

        Not enforced by ``register``; provided for future use (e.g. an LLM
        decision verifier). Exact fills do not count as exceeding.

        Args:
            start: Window start time.
            end: Window end time.
            resources: The resources that would be added.

        Returns:
            True if any dimension would exceed capacity within the window.
        """
        boundaries = {start}
        for allocation in self.allocations:
            if allocation.overlaps(start, end) and start < allocation.start:
                boundaries.add(allocation.start)
        for time in sorted(boundaries):
            projected = self.usage_at(time) + resources
            if any(
                getattr(projected, f.name) > getattr(self.capacity, f.name)
                for f in fields(self.capacity)
            ):
                return True
        return False

    def snapshot(self, now: float, horizon: float | None = None) -> PoolSnapshot:
        """Build a view of the pool at ``now`` for decision making.

        Args:
            now: Current virtual time.
            horizon: Optional look-ahead window in seconds; only allocations
                starting before ``now + horizon`` are included.

        Returns:
            The pool snapshot.
        """
        limit = None if horizon is None else now + horizon
        future = [a for a in self.allocations if a.end > now and (limit is None or a.start < limit)]
        future.sort(key=lambda a: (a.start, a.end, a.task_id))
        return PoolSnapshot(
            now=now,
            capacity=self.capacity,
            usage=self.usage_at(now),
            utilization=self.utilization_at(now),
            future_allocations=tuple(future),
        )
