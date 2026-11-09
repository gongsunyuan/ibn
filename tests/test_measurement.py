from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ibn.measurement import compute_actual_metrics, score_feasibility

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "data" / "metrics.json").open(encoding="utf-8") as file:
    MODEL = json.load(file)["measurement_models"]["batch_resource_v1"]
with (ROOT / "data" / "samples.json").open(encoding="utf-8") as file:
    SAMPLES = json.load(file)
P02 = next(sample for sample in SAMPLES if sample["sample_id"] == "P02")


def make_allocation(start=0.0, end=14400.0, **resource_overrides):
    resources = {
        "memory_gb": 8.0,
        "cpu_cores": 4,
        "bandwidth_gbps": 2.0,
        "disk_gb": 220.0,
    }
    resources.update(resource_overrides)
    return {
        "task_id": "P02",
        "start": start,
        "end": end,
        "resources": resources,
    }


def test_p02_low_resource_allocation_is_feasible():
    metrics = compute_actual_metrics(
        P02, make_allocation(), MODEL, observed={"peak_utilization": 0.5}
    )

    assert metrics == {
        "peak_utilization": 0.5,
        "start_time_s": 0.0,
        "wait_time_s": 0,
        "allocated_memory_gb": 8.0,
        "allocated_cpu_cores": 4,
        "allocated_bandwidth_gbps": 2.0,
        "allocated_disk_gb": 220.0,
        "effective_cpu_cores": 4,
        "resource_profile": {"cpu_cores": 4, "memory_gb": 8.0},
        "execution_time_s": 14400.0,
        "completion_time_s": 14400.0,
    }
    assert score_feasibility(P02, metrics, MODEL) == {
        "score": 1.0,
        "passed": True,
        "diagnostics": [],
    }


def test_none_allocation_has_no_metrics():
    assert compute_actual_metrics(P02, None, MODEL, observed={"peak_utilization": 0.5}) == {}


def test_execution_time_uses_max_of_cpu_and_transfer_time():
    allocation = make_allocation(end=20000.0, cpu_cores=16, bandwidth_gbps=0.1)

    metrics = compute_actual_metrics(P02, allocation, MODEL)

    assert metrics["effective_cpu_cores"] == 8
    assert metrics["execution_time_s"] == pytest.approx(17600.0)
    assert metrics["completion_time_s"] == pytest.approx(17600.0)


def test_wait_time_contributes_to_completion_time():
    metrics = compute_actual_metrics(P02, make_allocation(start=600.0, end=15000.0), MODEL)

    assert metrics["start_time_s"] == 600.0
    assert metrics["wait_time_s"] == 600.0
    assert metrics["execution_time_s"] == 14400.0
    assert metrics["completion_time_s"] == 15000.0


@pytest.mark.parametrize(
    ("resource_overrides", "failed_rule"),
    [
        ({"memory_gb": 7.0}, "memory_feasible"),
        ({"disk_gb": 219.0}, "disk_feasible"),
        ({"cpu_cores": 0}, "cpu_feasible"),
        ({"bandwidth_gbps": 0.0}, "bandwidth_feasible"),
    ],
)
def test_each_required_resource_can_make_workload_infeasible(resource_overrides, failed_rule):
    metrics = compute_actual_metrics(P02, make_allocation(**resource_overrides), MODEL)

    result = score_feasibility(P02, metrics, MODEL)

    assert result["score"] == pytest.approx(0.75)
    assert result["passed"] is False
    assert [diagnostic["rule_id"] for diagnostic in result["diagnostics"]] == [failed_rule]
    assert result["diagnostics"][0]["reason"] == "rule_violated"
    if failed_rule in {"cpu_feasible", "bandwidth_feasible"}:
        assert metrics["execution_time_s"] is None
        assert metrics["completion_time_s"] is None


def test_all_zero_resources_do_not_cause_division_by_zero():
    allocation = make_allocation(memory_gb=0.0, cpu_cores=0, bandwidth_gbps=0.0, disk_gb=0.0)

    metrics = compute_actual_metrics(P02, allocation, MODEL)
    result = score_feasibility(P02, metrics, MODEL)

    assert metrics["effective_cpu_cores"] == 0
    assert metrics["execution_time_s"] is None
    assert metrics["completion_time_s"] is None
    assert result["score"] == 0.0
    assert result["passed"] is False
    assert len(result["diagnostics"]) == 4


def test_zero_workload_needs_no_cpu_or_bandwidth():
    sample = deepcopy(P02)
    sample["validate"]["reference"]["workload"]["cpu_core_seconds"] = 0
    sample["validate"]["reference"]["workload"]["transfer_gb"] = 0
    allocation = make_allocation(end=0.0, cpu_cores=0, bandwidth_gbps=0.0)

    metrics = compute_actual_metrics(sample, allocation, MODEL)
    result = score_feasibility(sample, metrics, MODEL)

    assert metrics["execution_time_s"] == 0.0
    assert metrics["completion_time_s"] == 0
    assert result == {"score": 1.0, "passed": True, "diagnostics": []}


def test_start_before_arrival_is_rejected():
    with pytest.raises(ValueError, match="start.*arrival"):
        compute_actual_metrics(P02, make_allocation(start=-1.0, end=1.0), MODEL)


def test_end_before_start_is_rejected():
    with pytest.raises(ValueError, match="end.*start"):
        compute_actual_metrics(P02, make_allocation(start=10.0, end=9.0), MODEL)


@pytest.mark.parametrize("resource_name", ["memory_gb", "cpu_cores", "bandwidth_gbps", "disk_gb"])
def test_negative_resources_are_rejected(resource_name):
    with pytest.raises(ValueError, match="must not be negative"):
        compute_actual_metrics(P02, make_allocation(**{resource_name: -1}), MODEL)


def test_missing_metrics_are_infeasible_and_diagnosed():
    result = score_feasibility(P02, {}, MODEL)

    assert result["score"] == 0.0
    assert result["passed"] is False
    assert len(result["diagnostics"]) == 4
    assert {diagnostic["reason"] for diagnostic in result["diagnostics"]} == {"missing_metric"}
    assert {diagnostic["actual"] for diagnostic in result["diagnostics"]} == {None}


@pytest.mark.parametrize("field", ["start", "end", "resources"])
def test_missing_allocation_fields_are_rejected(field):
    allocation = make_allocation()
    del allocation[field]

    with pytest.raises(ValueError, match=f"allocation.{field}.*required"):
        compute_actual_metrics(P02, allocation, MODEL)


def test_missing_resource_value_is_rejected():
    allocation = make_allocation()
    del allocation["resources"]["cpu_cores"]

    with pytest.raises(ValueError, match="allocation.resources.cpu_cores.*required"):
        compute_actual_metrics(P02, allocation, MODEL)


def test_allocation_resources_must_be_an_object():
    allocation = make_allocation()
    allocation["resources"] = []

    with pytest.raises(TypeError, match="allocation.resources must be an object"):
        compute_actual_metrics(P02, allocation, MODEL)
