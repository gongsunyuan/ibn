from __future__ import annotations

from dataclasses import dataclass
from typing import Self


class InsufficientError(Exception):
    """Raised when a resource dimension lacks enough remaining capacity."""

    def __init__(self, name: str):
        super().__init__(f"Insufficient remaining capacity for `{name}`")


class TenantQuotaExceededError(Exception):
    """Raised when a tenant's aggregate usage exceeds its assigned quota."""

    def __init__(self, tenant_id: str):
        super().__init__(f"Tenant quota exceeded for `{tenant_id}`")


@dataclass
class Source:
    """A capacity vector describing consumable compute/network resources.

    Attributes:
        memory: Memory in GB.
        cpu_num: Number of CPU cores.
        network_bandwidth: Network bandwidth in Gbps.
        hardware_bandwidth: Hardware bandwidth in Gbps.
    """

    memory: float
    cpu_num: int
    network_bandwidth: float
    hardware_bandwidth: float

    def __add__(self, other: Self) -> Source:
        """Add another Source component-wise.

        Args:
            other: The Source to add.

        Returns:
            A new Source with per-dimension sums.
        """
        return Source(
            self.memory + other.memory,
            self.cpu_num + other.cpu_num,
            self.network_bandwidth + other.network_bandwidth,
            self.hardware_bandwidth + other.hardware_bandwidth,
        )

    def __sub__(self, other: Self) -> Source:
        """Subtract another Source component-wise.

        Args:
            other: The Source to subtract.

        Returns:
            A new Source with per-dimension differences.

        Raises:
            InsufficientError: If any dimension of ``self`` is less than
                the corresponding dimension of ``other``.
        """
        def check(name: str, a: float, b: float) -> None:
            if a < b:
                raise InsufficientError(name)

        check("memory", self.memory, other.memory)
        check("cpu_num", self.cpu_num, other.cpu_num)
        check("network_bandwidth", self.network_bandwidth, other.network_bandwidth)
        check("hardware_bandwidth", self.hardware_bandwidth, other.hardware_bandwidth)
        return Source(
            self.memory - other.memory,
            self.cpu_num - other.cpu_num,
            self.network_bandwidth - other.network_bandwidth,
            self.hardware_bandwidth - other.hardware_bandwidth,
        )


@dataclass
class SLA:
    """The service-level state of a pool, derived from its utilization.

    Attributes:
        latency_ms: Estimated p99 latency in milliseconds.
        reliability: Estimated availability as a fraction in ``[0, 1]``.
        throughput_mbps: Reserved throughput in Mbps, if applicable.
        packet_loss: Reserved packet loss as a fraction, if applicable.
        jitter_ms: Reserved jitter in milliseconds, if applicable.
    """

    latency_ms: float
    reliability: float
    throughput_mbps: float | None = None
    packet_loss: float | None = None
    jitter_ms: float | None = None
