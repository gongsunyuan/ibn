from __future__ import annotations

from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True)
class ResourceVector:
    """A capacity vector of consumable resources.

    Attributes:
        memory_gb: Memory in GB.
        cpu_cores: Number of CPU cores.
        bandwidth_gbps: Network bandwidth in Gbps.
        disk_gb: Disk space in GB.
    """

    memory_gb: float = 0.0
    cpu_cores: int = 0
    bandwidth_gbps: float = 0.0
    disk_gb: float = 0.0

    def __add__(self, other: Self) -> ResourceVector:
        """Add another vector component-wise."""
        return ResourceVector(
            self.memory_gb + other.memory_gb,
            self.cpu_cores + other.cpu_cores,
            self.bandwidth_gbps + other.bandwidth_gbps,
            self.disk_gb + other.disk_gb,
        )

    def __sub__(self, other: Self) -> ResourceVector:
        """Subtract another vector component-wise; negative values are allowed."""
        return ResourceVector(
            self.memory_gb - other.memory_gb,
            self.cpu_cores - other.cpu_cores,
            self.bandwidth_gbps - other.bandwidth_gbps,
            self.disk_gb - other.disk_gb,
        )
