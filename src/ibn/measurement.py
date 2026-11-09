from __future__ import annotations

import math
import operator

_RESOURCE_METRICS = {
    "memory_gb": "allocated_memory_gb",
    "cpu_cores": "allocated_cpu_cores",
    "bandwidth_gbps": "allocated_bandwidth_gbps",
    "disk_gb": "allocated_disk_gb",
}

_COMPARATORS = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
    "==": operator.eq,
    "!=": operator.ne,
}


def _finite_number(value: object, field: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    return value


def _compare(actual: object, op: str, expected: object) -> bool:
    try:
        comparator = _COMPARATORS[op]
    except KeyError as exc:
        raise ValueError(f"unsupported comparison operator: {op}") from exc
    return comparator(actual, expected)


def _resolve_reference(reference: str, sample: dict) -> object:
    current = sample["validate"]["reference"]
    try:
        for part in reference.split("."):
            current = current[part]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid value reference: {reference}") from exc
    return current


def _condition_applies(condition: str, sample: dict) -> bool:
    for op in (">=", "<=", "==", "!=", ">", "<"):
        if op in condition:
            reference, raw_expected = condition.split(op, 1)
            actual = _resolve_reference(reference.strip(), sample)
            try:
                expected = float(raw_expected.strip())
            except ValueError as exc:
                raise ValueError(f"invalid feasibility condition: {condition}") from exc
            return _compare(actual, op, expected)
    raise ValueError(f"invalid feasibility condition: {condition}")


def compute_actual_metrics(
    sample: dict,
    allocation: dict | None,
    model: dict,
    observed: dict | None = None,
) -> dict:
    """Compute deterministic workload metrics for one allocation.

    Args:
        sample: Dataset sample containing its arrival time and reference workload.
        allocation: Allocation with ``task_id``, ``start``, ``end``, and ``resources``.
        model: The ``measurement_models.batch_resource_v1`` model document.
        observed: Optional measured metrics to merge. Derived allocation and workload
            metrics take precedence over observed fields with the same names.

    Returns:
        Actual metrics, or an empty dict when ``allocation`` is None. If positive work
        lacks the required CPU cores or bandwidth, ``execution_time_s`` and
        ``completion_time_s`` are None because no normal completion time exists.

    Raises:
        TypeError: If the allocation or its resources are not objects.
        ValueError: If a required allocation field is missing, a time or resource is not
            finite, the allocation starts before arrival, its end precedes its start, or any
            allocated resource is negative.
    """
    if allocation is None:
        return {}
    if not isinstance(allocation, dict):
        raise TypeError("allocation must be an object")
    for field in ("start", "end"):
        if field not in allocation:
            raise ValueError(f"allocation.{field} is required")

    arrival = _finite_number(sample["simulate"]["arrival_time_s"], "task arrival time")
    start = _finite_number(allocation["start"], "allocation.start")
    end = _finite_number(allocation["end"], "allocation.end")
    if start < arrival:
        raise ValueError("allocation.start must be greater than or equal to task arrival time")
    if end < start:
        raise ValueError("allocation.end must be greater than or equal to allocation.start")

    if "resources" not in allocation:
        raise ValueError("allocation.resources is required")
    resources = allocation["resources"]
    if not isinstance(resources, dict):
        raise TypeError("allocation.resources must be an object")

    allocated = {}
    for resource_name, metric_name in _RESOURCE_METRICS.items():
        if resource_name not in resources:
            raise ValueError(f"allocation.resources.{resource_name} is required")
        value = _finite_number(resources[resource_name], f"allocation.resources.{resource_name}")
        if value < 0:
            raise ValueError(f"allocation.resources.{resource_name} must not be negative")
        allocated[metric_name] = value

    workload = sample["validate"]["reference"]["workload"]
    cpu_work = workload["cpu_core_seconds"]
    transfer_gb = workload["transfer_gb"]
    effective_cpu_cores = min(allocated["allocated_cpu_cores"], workload["parallelism"])

    executable = True
    cpu_time_s = 0.0
    if cpu_work > 0:
        if effective_cpu_cores == 0:
            executable = False
        else:
            cpu_time_s = cpu_work / effective_cpu_cores

    transfer_time_s = 0.0
    if transfer_gb > 0:
        bandwidth = allocated["allocated_bandwidth_gbps"]
        if bandwidth == 0:
            executable = False
        else:
            transfer_time_s = transfer_gb * 8 / bandwidth

    wait_time_s = max(0, start - arrival)
    execution_time_s = max(cpu_time_s, transfer_time_s) if executable else None
    completion_time_s = wait_time_s + execution_time_s if execution_time_s is not None else None

    metrics = dict(observed) if observed is not None else {}
    metrics.update(
        {
            "start_time_s": start,
            "wait_time_s": wait_time_s,
            **allocated,
            "effective_cpu_cores": effective_cpu_cores,
            "resource_profile": {
                "cpu_cores": allocated["allocated_cpu_cores"],
                "memory_gb": allocated["allocated_memory_gb"],
            },
            "execution_time_s": execution_time_s,
            "completion_time_s": completion_time_s,
        }
    )
    return metrics


def score_feasibility(sample: dict, actual_metrics: dict, model: dict) -> dict:
    """Score the applicable workload feasibility rules.

    Args:
        sample: Dataset sample containing the reference workload.
        actual_metrics: Metrics produced by :func:`compute_actual_metrics`.
        model: Model document containing ``feasibility_rules``.

    Returns:
        A dict with the mean rule-satisfaction ``score``, whether all applicable rules
        ``passed``, and failure ``diagnostics``. Missing metrics count as failed rules;
        rules whose ``when`` condition is false are excluded from the denominator.

    Raises:
        ValueError: If a rule or condition uses an unsupported operator or reference.
    """
    diagnostics = []
    applicable_count = 0
    satisfied_count = 0

    for rule in model.get("feasibility_rules", []):
        condition = rule.get("when")
        if condition is not None and not _condition_applies(condition, sample):
            continue

        applicable_count += 1
        metric = rule["metric"]
        op = rule["op"]
        expected = (
            _resolve_reference(rule["value_ref"], sample) if "value_ref" in rule else rule["value"]
        )
        actual = actual_metrics.get(metric)

        if actual is None:
            reason = "missing_metric"
            passed = False
        else:
            passed = _compare(actual, op, expected)
            reason = "rule_violated"

        if passed:
            satisfied_count += 1
        else:
            diagnostics.append(
                {
                    "rule_id": rule["rule_id"],
                    "metric": metric,
                    "actual": actual,
                    "expected": expected,
                    "op": op,
                    "reason": reason,
                }
            )

    score = satisfied_count / applicable_count if applicable_count else 1.0
    return {
        "score": score,
        "passed": satisfied_count == applicable_count,
        "diagnostics": diagnostics,
    }
