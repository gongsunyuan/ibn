from __future__ import annotations

import asyncio
import copy
import threading
from collections import deque
from dataclasses import fields
from datetime import UTC, datetime
from typing import TypedDict

from .source import SLA, InsufficientError, Source, TenantQuotaExceededError
from .user import UserRequest


class TenantView(TypedDict):
    tenant_id: str
    usage: Source
    quota: Source | None


class Pool:
    """A thread-safe multi-tenant resource pool with capacity and SLA tracking.

    Tracks a single shared capacity upper limit, per-tenant quotas and usage,
    and derives a current service-level state from bottleneck utilization.
    """

    def __init__(
        self,
        memory_limit: float,
        cpu_num_limit: int,
        network_bandwidth_limit: float,
        hardware_bandwidth_limit: float,
        base_latency_ms: float = 1.0,
        latency_slope_ms: float = 10.0,
        base_reliability: float = 1.0,
        reliability_slope: float = 0.1,
        tenant_quotas: dict[str, Source] | None = None,
    ):
        """Initialize the pool.

        Args:
            memory_limit: Total memory capacity in GB.
            cpu_num_limit: Total number of CPU cores.
            network_bandwidth_limit: Total network bandwidth in Gbps.
            hardware_bandwidth_limit: Total hardware bandwidth in Gbps.
            base_latency_ms: Latency at zero utilization, in milliseconds.
            latency_slope_ms: Latency increase per unit of utilization.
            base_reliability: Reliability at zero utilization, in ``[0, 1]``.
            reliability_slope: Reliability decrease per unit of utilization.
            tenant_quotas: Optional mapping of tenant id to its quota.
        """
        self.upper_limit: Source = Source(
            memory_limit,
            cpu_num_limit,
            network_bandwidth_limit,
            hardware_bandwidth_limit,
        )
        self.base_latency_ms: float = base_latency_ms
        self.latency_slope_ms: float = latency_slope_ms
        self.base_reliability: float = base_reliability
        self.reliability_slope: float = reliability_slope
        self.tenant_quotas: dict[str, Source] = tenant_quotas or {}
        self.tenant_usage: dict[str, Source] = {}
        self.request_queue: deque[UserRequest] = deque()
        self._lock: threading.RLock = threading.RLock()
        self.reset()

    def reset(self):
        """Reset current capacity to the upper limit and clear tenant usage."""
        self.current_source: Source = copy.copy(self.upper_limit)
        self.tenant_usage = {}

    def utilization(self) -> dict[str, float]:
        """Return per-dimension utilization as fractions in ``[0, 1]``.

        Returns:
            A mapping of resource dimension name to its utilization fraction.
        """
        with self._lock:
            used = self.upper_limit - self.current_source
            return {
                f.name: getattr(used, f.name) / getattr(self.upper_limit, f.name)
                for f in fields(self.upper_limit)
            }

    @property
    def current_sla(self) -> SLA:
        """Derive the current service-level state from bottleneck utilization.

        Returns:
            The current SLA, where latency and reliability are linearly
            mapped from the maximum utilization across all dimensions.
        """
        with self._lock:
            utilization = max(self.utilization().values())
            return SLA(
                latency_ms=self.base_latency_ms + self.latency_slope_ms * utilization,
                reliability=max(
                    0.0, self.base_reliability - self.reliability_slope * utilization
                ),
            )

    def tenant_view(self, tenant_id: str) -> TenantView:
        """Return an isolated view of a single tenant's usage and quota.

        Args:
            tenant_id: Identifier of the tenant to inspect.

        Returns:
            A dict with keys ``tenant_id``, ``usage`` (Source), and
            ``quota`` (Source or None if no quota is set).
        """
        with self._lock:
            return {
                "tenant_id": tenant_id,
                "usage": self.tenant_usage.get(tenant_id, Source(0.0, 0, 0.0, 0.0)),
                "quota": self.tenant_quotas.get(tenant_id),
            }

    def set_tenant_quota(self, tenant_id: str, quota: Source):
        """Set or update a tenant's resource quota.

        Args:
            tenant_id: Identifier of the tenant.
            quota: The new per-tenant capacity limit.
        """
        with self._lock:
            self.tenant_quotas[tenant_id] = quota

    def allocate(self, user_request: UserRequest):
        """Allocate capacity for a request after quota and capacity checks.

        Args:
            user_request: The request to allocate.

        Raises:
            TenantQuotaExceededError: If the tenant's aggregate usage would
                exceed its quota.
            InsufficientError: If the shared pool lacks remaining capacity.
        """
        with self._lock:
            requirement = user_request.requirement
            tenant_id = user_request.tenant_id
            used = self.tenant_usage.get(tenant_id, Source(0.0, 0, 0.0, 0.0))
            quota = self.tenant_quotas.get(tenant_id)
            if quota is not None:
                try:
                    _ = quota - (used + requirement)
                except InsufficientError:
                    raise TenantQuotaExceededError(tenant_id)
            self.current_source = self.current_source - requirement
            self.tenant_usage[tenant_id] = used + requirement
            self.request_queue.append(user_request)

    def run_once(self):
        """Release expired requests, restoring pool and tenant capacity."""
        with self._lock:
            now = datetime.now(UTC)
            expired = [
                r for r in self.request_queue if r.start_time + r.duration <= now
            ]
            for request in expired:
                self.request_queue.remove(request)
                self.current_source = self.current_source + request.requirement
                self.tenant_usage[request.tenant_id] = (
                    self.tenant_usage[request.tenant_id] - request.requirement
                )

    async def run(self):
        """Run the background release loop, invoking ``run_once`` every second."""
        while True:
            self.run_once()
            await asyncio.sleep(1)
