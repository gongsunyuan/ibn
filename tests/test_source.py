import pytest

from ibn.source import SLA, InsufficientError, Source


def test_pool_source_add():
    """Adding two Sources sums each dimension component-wise."""
    source1 = Source(2.0, 2, 2.0, 2.0)
    source2 = Source(1.0, 1, 1.0, 1.0)
    assert source1 + source2 == Source(3.0, 3, 3.0, 3.0)


def test_pool_source_sub():
    """Subtracting a smaller Source yields the per-dimension difference."""
    source1 = Source(2.0, 2, 2.0, 2.0)
    source2 = Source(1.0, 1, 1.0, 1.0)
    assert source1 - source2 == Source(1.0, 1, 1.0, 1.0)


def test_pool_source_sub_negative():
    """Subtracting a larger Source raises InsufficientError."""
    small = Source(1.0, 1, 1.0, 1.0)
    large = Source(2.0, 2, 2.0, 2.0)
    with pytest.raises(InsufficientError):
        _ = small - large


def test_sla_defaults():
    """Optional SLA fields default to None."""
    sla = SLA(latency_ms=1.0, reliability=0.99)
    assert sla.throughput_mbps is None
    assert sla.packet_loss is None
    assert sla.jitter_ms is None


def test_sla_equality():
    """Two SLAs with equal fields compare equal."""
    assert SLA(2.0, 0.9) == SLA(2.0, 0.9)
