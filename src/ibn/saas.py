from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .pool import Pool
from .source import InsufficientError, Source, TenantQuotaExceededError
from .user import UserRequest


def load_pool() -> Pool:
    """Build a Pool from environment variables, falling back to defaults.

    Returns:
        A configured Pool instance.
    """
    return Pool(
        memory_limit=float(os.environ.get("POOL_MEMORY", "100.0")),
        cpu_num_limit=int(os.environ.get("POOL_CPU_NUM", "64")),
        network_bandwidth_limit=float(
            os.environ.get("POOL_NETWORK_BANDWIDTH", "100.0")
        ),
        hardware_bandwidth_limit=float(
            os.environ.get("POOL_HARDWARE_BANDWIDTH", "100.0")
        ),
        base_latency_ms=float(os.environ.get("POOL_BASE_LATENCY_MS", "1.0")),
        latency_slope_ms=float(os.environ.get("POOL_LATENCY_SLOPE_MS", "10.0")),
        base_reliability=float(os.environ.get("POOL_BASE_RELIABILITY", "1.0")),
        reliability_slope=float(os.environ.get("POOL_RELIABILITY_SLOPE", "0.1")),
    )


pool = load_pool()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Start the pool's background release loop and cancel it on shutdown."""
    task = asyncio.create_task(pool.run())
    yield
    _ = task.cancel()


app = FastAPI(title="SaaS Resource Pool", lifespan=lifespan)


class RequirementModel(BaseModel):
    """Request payload describing the resource requirement.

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


class TenantModel(RequirementModel):
    """Request payload for registering a tenant with a quota.

    Attributes:
        tenant_id: Identifier of the tenant to register.
    """

    tenant_id: str


class RequestModel(BaseModel):
    """Request payload for allocating resources to a tenant.

    Attributes:
        tenant_id: Identifier of the requesting tenant.
        duration_seconds: How long to hold the resources, in seconds.
        start_time: Optional start time (UTC); defaults to now.
        requirement: The resource capacity to allocate.
    """

    tenant_id: str
    duration_seconds: float
    start_time: datetime | None = None
    requirement: RequirementModel


@app.post("/tenants", status_code=201)
def create_tenant(model: TenantModel):
    """Register a tenant and set its resource quota."""
    pool.set_tenant_quota(
        model.tenant_id,
        Source(
            model.memory,
            model.cpu_num,
            model.network_bandwidth,
            model.hardware_bandwidth,
        ),
    )
    return {"tenant_id": model.tenant_id, "accepted": True}


@app.post("/requests", status_code=201)
def create_request(model: RequestModel):
    """Allocate resources for a tenant request.

    Raises:
        HTTPException: 409 if the tenant quota is exceeded or the pool lacks
            remaining capacity.
    """
    start_time = model.start_time or datetime.now(UTC)
    if start_time.tzinfo is None:
        start_time = start_time.replace(tzinfo=UTC)
    requirement = model.requirement
    user_request = UserRequest(
        timedelta(seconds=model.duration_seconds),
        start_time,
        Source(
            requirement.memory,
            requirement.cpu_num,
            requirement.network_bandwidth,
            requirement.hardware_bandwidth,
        ),
        model.tenant_id,
    )
    try:
        pool.allocate(user_request)
    except TenantQuotaExceededError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except InsufficientError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    return {"tenant_id": model.tenant_id, "accepted": True}


@app.get("/pool")
def get_pool():
    """Return the full pool state for administrative inspection."""
    return {
        "current_source": pool.current_source.__dict__,
        "queue_length": len(pool.request_queue),
        "utilization": pool.utilization(),
        "current_sla": pool.current_sla.__dict__,
        "tenant_usage": {k: v.__dict__ for k, v in pool.tenant_usage.items()},
        "tenant_quotas": {k: v.__dict__ for k, v in pool.tenant_quotas.items()},
    }


@app.get("/tenant/pool")
def get_tenant_pool(tenant_id: str) -> dict[str, object]:
    """Return an isolated pool view scoped to a single tenant.

    Args:
        tenant_id: Identifier of the tenant to inspect.
    """
    view = pool.tenant_view(tenant_id)
    return {
        "tenant_id": view["tenant_id"],
        "usage": view["usage"].__dict__,
        "quota": view["quota"].__dict__ if view["quota"] else None,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("ibn.saas:app", host="0.0.0.0", port=10086, reload=True)
