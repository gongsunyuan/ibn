from __future__ import annotations

import heapq
from collections.abc import Callable

Callback = Callable[[], None]


class VirtualClock:
    """A monotonic virtual clock in seconds, advanced only by the event loop."""

    def __init__(self, start: float = 0.0):
        self._now: float = float(start)

    @property
    def now(self) -> float:
        return self._now

    def advance_to(self, time: float) -> None:
        """Advance the clock to ``time``.

        Args:
            time: Target virtual time; must not be earlier than the current time.

        Raises:
            ValueError: If ``time`` is before the current time.
        """
        if time < self._now:
            raise ValueError(f"cannot move clock back: {self._now} -> {time}")
        self._now = float(time)


class EventQueue:
    """A deterministic priority queue of time-stamped callbacks.

    Events fire in time order; same-time events fire in scheduling order.
    """

    def __init__(self):
        self._heap: list[tuple[float, int, Callback]] = []
        self._seq: int = 0

    def schedule(self, time: float, callback: Callback) -> None:
        """Schedule ``callback`` to fire at the given virtual time."""
        heapq.heappush(self._heap, (float(time), self._seq, callback))
        self._seq += 1

    @property
    def next_time(self) -> float:
        """The time of the earliest pending event."""
        return self._heap[0][0]

    def __len__(self) -> int:
        return len(self._heap)

    def pop(self) -> tuple[float, Callback]:
        """Remove and return the earliest ``(time, callback)`` pair."""
        time, _, callback = heapq.heappop(self._heap)
        return time, callback
