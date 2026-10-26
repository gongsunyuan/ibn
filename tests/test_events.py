import pytest

from ibn.events import EventQueue, VirtualClock


def test_clock_starts_and_advances():
    """The clock starts at the given time and advances monotonically."""
    clock = VirtualClock()
    assert clock.now == 0.0
    clock.advance_to(5.0)
    assert clock.now == 5.0


def test_clock_rejects_backwards():
    """Moving the clock backwards raises ValueError."""
    clock = VirtualClock(10.0)
    with pytest.raises(ValueError):
        clock.advance_to(9.0)


def test_queue_orders_by_time():
    """Events fire in time order regardless of scheduling order."""
    queue = EventQueue()
    fired: list[str] = []
    queue.schedule(3.0, lambda: fired.append("c"))
    queue.schedule(1.0, lambda: fired.append("a"))
    queue.schedule(2.0, lambda: fired.append("b"))
    while queue:
        _, callback = queue.pop()
        callback()
    assert fired == ["a", "b", "c"]


def test_queue_same_time_fifo():
    """Same-time events fire in scheduling order."""
    queue = EventQueue()
    fired: list[str] = []
    queue.schedule(1.0, lambda: fired.append("first"))
    queue.schedule(1.0, lambda: fired.append("second"))
    while queue:
        _, callback = queue.pop()
        callback()
    assert fired == ["first", "second"]


def test_queue_next_time():
    """next_time reports the earliest pending event."""
    queue = EventQueue()
    queue.schedule(2.0, lambda: None)
    queue.schedule(1.0, lambda: None)
    assert queue.next_time == 1.0
