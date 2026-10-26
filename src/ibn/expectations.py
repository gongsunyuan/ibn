from __future__ import annotations

import math
import re
from typing import Any

_ATOMIC_TYPES = frozenset(
    {
        "exact",
        "threshold",
        "interval",
        "target",
        "ordinal",
        "categorical",
        "monotonic",
        "relative",
        "set",
    }
)
_ORDINAL_MAPPING_PATTERN = re.compile(
    r"(<=|>=|<|>|==|=)\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


def score_expectation(
    expectation: dict[str, Any], actual_metrics: dict[str, Any], baselines: dict[str, Any]
) -> dict[str, Any]:
    """Score one atomic expectation against measured metrics.

    Args:
        expectation: Atomic expectation definition, including ``type``, ``metric``, and
            ``kind``. Hard expectations report constraint satisfaction through ``passed``;
            soft expectations always return ``passed=None``.
        actual_metrics: Measured values keyed by metric name.
        baselines: Baseline records keyed by baseline ID. Each record contains metric values.

    Returns:
        A dictionary with ``score``, ``passed``, and ``diagnostics``. Scores are clamped to
        the range 0-1. A score that cannot be computed is ``None`` and has an ``unscored``
        diagnostic rather than being treated as zero.

    Raises:
        TypeError: If an input container or a definition field has the wrong type.
        ValueError: If the expectation type is unknown or its definition is invalid.
    """
    if not isinstance(expectation, dict):
        raise TypeError("expectation must be a dict")
    expectation_type = expectation.get("type")
    if not isinstance(expectation_type, str) or expectation_type not in _ATOMIC_TYPES:
        raise ValueError(f"unknown expectation type: {expectation_type!r}")
    if not isinstance(actual_metrics, dict):
        raise TypeError("actual_metrics must be a dict")
    if not isinstance(baselines, dict):
        raise TypeError("baselines must be a dict")
    if expectation.get("kind") not in {"hard", "soft"}:
        raise ValueError("expectation.kind must be 'hard' or 'soft'")
    if not isinstance(expectation.get("metric"), str) or not expectation["metric"]:
        raise ValueError("expectation.metric must be a non-empty string")

    if expectation_type == "exact":
        return _score_exact(expectation, actual_metrics)
    if expectation_type == "threshold":
        return _score_threshold(expectation, actual_metrics)
    if expectation_type == "interval":
        return _score_interval(expectation, actual_metrics)
    if expectation_type == "target":
        return _score_target(expectation, actual_metrics)
    if expectation_type == "ordinal":
        return _score_ordinal(expectation, actual_metrics)
    if expectation_type == "categorical":
        return _score_categorical(expectation, actual_metrics)
    if expectation_type == "monotonic":
        return _score_monotonic(expectation, actual_metrics, baselines)
    if expectation_type == "relative":
        return _score_relative(expectation, actual_metrics, baselines)
    return _score_set(expectation, actual_metrics)


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _non_negative_number(value: object, name: str) -> float:
    number = _number(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


def _compare(actual: float, op: str, expected: float) -> bool:
    if op == "<":
        return actual < expected
    if op == "<=":
        return actual <= expected
    if op == ">":
        return actual > expected
    if op == ">=":
        return actual >= expected
    if op in {"=", "=="}:
        return actual == expected
    raise ValueError(f"unsupported comparison operator: {op!r}")


def _unscored(
    expectation: dict[str, Any], reason: str, message: str, **details: object
) -> dict[str, Any]:
    diagnostic = {
        "code": "unscored",
        "reason": reason,
        "expectation_id": expectation.get("id"),
        "metric": expectation["metric"],
        "message": message,
    }
    diagnostic.update(details)
    return {"score": None, "passed": None, "diagnostics": [diagnostic]}


def _scored(
    expectation: dict[str, Any],
    *,
    actual: object,
    expected: object,
    rule: str,
    score: float,
    satisfied: bool,
) -> dict[str, Any]:
    score = float(min(1.0, max(0.0, score)))
    passed = satisfied if expectation["kind"] == "hard" else None
    diagnostics = []
    if score < 1.0:
        if passed is False:
            code = "constraint_failed"
        elif score > 0.0:
            code = "partial_credit"
        else:
            code = "expectation_not_met"
        diagnostics.append(
            {
                "code": code,
                "expectation_id": expectation.get("id"),
                "metric": expectation["metric"],
                "actual": actual,
                "expected": expected,
                "rule": rule,
                "score": score,
            }
        )
    return {"score": score, "passed": passed, "diagnostics": diagnostics}


def _metric_value(
    expectation: dict[str, Any], actual_metrics: dict[str, Any]
) -> tuple[object, dict[str, Any] | None]:
    metric = expectation["metric"]
    if metric not in actual_metrics or actual_metrics[metric] is None:
        return None, _unscored(
            expectation,
            "missing_metric",
            f"actual metric {metric!r} is missing",
        )
    return actual_metrics[metric], None


def _numeric_metric(
    expectation: dict[str, Any], actual_metrics: dict[str, Any]
) -> tuple[float | None, dict[str, Any] | None]:
    raw_value, unscored = _metric_value(expectation, actual_metrics)
    if unscored is not None:
        return None, unscored
    try:
        value = _number(raw_value, f"actual metric {expectation['metric']!r}")
    except (TypeError, ValueError):
        return None, _unscored(
            expectation,
            "invalid_metric",
            f"actual metric {expectation['metric']!r} must be a finite number",
            actual=raw_value,
        )
    return value, None


def _baseline_number(
    expectation: dict[str, Any], baselines: dict[str, Any], baseline_id: str
) -> tuple[float | None, dict[str, Any] | None]:
    metric = expectation["metric"]
    baseline = baselines.get(baseline_id)
    if baseline is None:
        return None, _unscored(
            expectation,
            "missing_baseline",
            f"baseline {baseline_id!r} is missing",
            baseline_id=baseline_id,
        )
    if not isinstance(baseline, dict):
        return None, _unscored(
            expectation,
            "invalid_baseline",
            f"baseline {baseline_id!r} must be a metric record",
            baseline_id=baseline_id,
        )
    if metric not in baseline or baseline[metric] is None:
        return None, _unscored(
            expectation,
            "missing_baseline_metric",
            f"baseline {baseline_id!r} has no metric {metric!r}",
            baseline_id=baseline_id,
        )
    raw_value = baseline[metric]
    try:
        value = _number(raw_value, f"baseline {baseline_id!r} metric {metric!r}")
    except (TypeError, ValueError):
        return None, _unscored(
            expectation,
            "invalid_baseline",
            f"baseline {baseline_id!r} metric {metric!r} must be a finite number",
            baseline_id=baseline_id,
            actual=raw_value,
        )
    return value, None


def _score_exact(expectation: dict[str, Any], actual_metrics: dict[str, Any]) -> dict[str, Any]:
    expected = _number(expectation.get("value"), "exact.value")
    epsilon = _non_negative_number(expectation.get("epsilon", 0.0), "exact.epsilon")
    max_deviation = expectation.get("max_deviation")
    if max_deviation is not None:
        max_deviation = _non_negative_number(max_deviation, "exact.max_deviation")
        if max_deviation < epsilon:
            raise ValueError("exact.max_deviation must be greater than or equal to epsilon")

    actual, unscored = _numeric_metric(expectation, actual_metrics)
    if unscored is not None:
        return unscored
    assert actual is not None
    deviation = abs(actual - expected)
    satisfied = deviation <= epsilon
    if satisfied:
        score = 1.0
    elif (
        expectation["kind"] == "hard"
        or max_deviation is None
        or max_deviation == epsilon
        or deviation >= max_deviation
    ):
        score = 0.0
    else:
        score = (max_deviation - deviation) / (max_deviation - epsilon)
    return _scored(
        expectation,
        actual=actual,
        expected=expected,
        rule="exact: abs(actual - value) <= epsilon; optional linear soft decay",
        score=score,
        satisfied=satisfied,
    )


def _score_threshold(expectation: dict[str, Any], actual_metrics: dict[str, Any]) -> dict[str, Any]:
    op = expectation.get("op")
    if op not in {"<", "<=", ">", ">="}:
        raise ValueError("threshold.op must be one of '<', '<=', '>', '>='")
    target = _number(expectation.get("value"), "threshold.value")
    actual, unscored = _numeric_metric(expectation, actual_metrics)
    if unscored is not None:
        return unscored
    assert actual is not None

    satisfied = _compare(actual, op, target)
    if satisfied or expectation["kind"] == "hard":
        score = 1.0 if satisfied else 0.0
    elif target == 0.0:
        score = 0.0
    else:
        if op in {"<", "<="}:
            if actual == 0.0:
                return _unscored(
                    expectation,
                    "zero_denominator",
                    "soft threshold ratio has a zero actual denominator",
                    actual=actual,
                    expected=target,
                )
            score = target / actual
        else:
            score = actual / target
    return _scored(
        expectation,
        actual=actual,
        expected=target,
        rule=f"threshold: actual {op} target; soft ratio clamped to [0, 1]",
        score=score,
        satisfied=satisfied,
    )


def _score_interval(expectation: dict[str, Any], actual_metrics: dict[str, Any]) -> dict[str, Any]:
    lo = _number(expectation.get("lo"), "interval.lo")
    hi = _number(expectation.get("hi"), "interval.hi")
    if lo > hi:
        raise ValueError("interval.lo must be less than or equal to interval.hi")
    max_deviation = expectation.get("max_deviation")
    if max_deviation is not None:
        max_deviation = _non_negative_number(max_deviation, "interval.max_deviation")

    actual, unscored = _numeric_metric(expectation, actual_metrics)
    if unscored is not None:
        return unscored
    assert actual is not None
    satisfied = lo <= actual <= hi
    if satisfied:
        score = 1.0
    elif expectation["kind"] == "hard" or max_deviation is None or max_deviation == 0.0:
        score = 0.0
    else:
        distance = lo - actual if actual < lo else actual - hi
        score = 1.0 - distance / max_deviation
    return _scored(
        expectation,
        actual=actual,
        expected=[lo, hi],
        rule="interval: closed [lo, hi]; optional distance-based linear soft decay",
        score=score,
        satisfied=satisfied,
    )


def _score_target(expectation: dict[str, Any], actual_metrics: dict[str, Any]) -> dict[str, Any]:
    target = _number(expectation.get("target"), "target.target")
    tolerance = _non_negative_number(expectation.get("tolerance"), "target.tolerance")
    max_deviation = _non_negative_number(expectation.get("max_deviation"), "target.max_deviation")
    if max_deviation < tolerance:
        raise ValueError("target.max_deviation must be greater than or equal to tolerance")

    actual, unscored = _numeric_metric(expectation, actual_metrics)
    if unscored is not None:
        return unscored
    assert actual is not None
    deviation = abs(actual - target)
    satisfied = deviation <= tolerance
    if satisfied:
        score = 1.0
    elif max_deviation == tolerance or deviation >= max_deviation:
        score = 0.0
    else:
        score = (max_deviation - deviation) / (max_deviation - tolerance)
    return _scored(
        expectation,
        actual=actual,
        expected=target,
        rule="target: full score within tolerance, then linear decay to max_deviation",
        score=score,
        satisfied=satisfied,
    )


def _ordinal_config(
    expectation: dict[str, Any],
) -> tuple[list[str], dict[str, tuple[str, float]], int]:
    scale = expectation.get("scale")
    if not isinstance(scale, list) or not scale or not all(isinstance(x, str) for x in scale):
        raise ValueError("ordinal.scale must be a non-empty list of strings")
    if len(set(scale)) != len(scale):
        raise ValueError("ordinal.scale levels must be unique")
    required = expectation.get("required")
    if required not in scale:
        raise ValueError("ordinal.required must name a level in scale")
    raw_mapping = expectation.get("mapping")
    if not isinstance(raw_mapping, dict) or set(raw_mapping) != set(scale):
        raise ValueError("ordinal.mapping must define exactly the levels in scale")

    mapping = {}
    for level, raw_rule in raw_mapping.items():
        if not isinstance(raw_rule, str):
            raise TypeError("ordinal mapping rules must be strings")
        match = _ORDINAL_MAPPING_PATTERN.fullmatch(raw_rule.strip())
        if match is None:
            raise ValueError(f"invalid ordinal mapping rule for {level!r}: {raw_rule!r}")
        op, raw_threshold = match.groups()
        mapping[level] = (op, _number(float(raw_threshold), "ordinal mapping threshold"))
    return scale, mapping, scale.index(required)


def _score_ordinal(expectation: dict[str, Any], actual_metrics: dict[str, Any]) -> dict[str, Any]:
    scale, mapping, required_index = _ordinal_config(expectation)
    actual, unscored = _numeric_metric(expectation, actual_metrics)
    if unscored is not None:
        return unscored
    assert actual is not None

    actual_level = None
    for level in reversed(scale):
        op, threshold = mapping[level]
        if _compare(actual, op, threshold):
            actual_level = level
            break
    required = expectation["required"]
    if actual_level is None:
        return _unscored(
            expectation,
            "ordinal_mapping_no_match",
            "actual value does not match any ordinal mapping rule",
            actual=actual,
            expected=required,
        )

    actual_index = scale.index(actual_level)
    difference = required_index - actual_index
    satisfied = difference <= 0
    score = 1.0 if satisfied else 0.5 if difference == 1 else 0.0
    return _scored(
        expectation,
        actual=actual,
        expected=required,
        rule=f"ordinal: mapped level {actual_level!r}; scale ordered worst to best",
        score=score,
        satisfied=satisfied,
    )


def _score_categorical(
    expectation: dict[str, Any], actual_metrics: dict[str, Any]
) -> dict[str, Any]:
    allowed = expectation.get("allowed")
    if not isinstance(allowed, list) or not allowed:
        raise ValueError("categorical.allowed must be a non-empty list")
    actual, unscored = _metric_value(expectation, actual_metrics)
    if unscored is not None:
        return unscored
    satisfied = actual in allowed
    return _scored(
        expectation,
        actual=actual,
        expected=allowed,
        rule="categorical: actual must be a member of allowed",
        score=1.0 if satisfied else 0.0,
        satisfied=satisfied,
    )


def _score_monotonic(
    expectation: dict[str, Any], actual_metrics: dict[str, Any], baselines: dict[str, Any]
) -> dict[str, Any]:
    direction = expectation.get("direction")
    if direction not in {"minimize", "maximize"}:
        raise ValueError("monotonic.direction must be 'minimize' or 'maximize'")
    normalize = expectation.get("normalize")
    if not isinstance(normalize, dict) or normalize.get("type") != "oracle":
        raise ValueError("monotonic.normalize.type must be 'oracle'")

    actual, unscored = _numeric_metric(expectation, actual_metrics)
    if unscored is not None:
        return unscored
    baseline, unscored = _baseline_number(expectation, baselines, "oracle")
    if unscored is not None:
        return unscored
    assert actual is not None
    assert baseline is not None
    if baseline == 0.0:
        return _unscored(
            expectation,
            "zero_baseline",
            "monotonic normalization baseline must not be zero",
            actual=actual,
            expected=baseline,
            baseline_id="oracle",
        )
    if direction == "minimize":
        if actual == 0.0:
            return _unscored(
                expectation,
                "zero_denominator",
                "minimization ratio has a zero actual denominator",
                actual=actual,
                expected=baseline,
                baseline_id="oracle",
            )
        score = baseline / actual
        satisfied = actual <= baseline
    else:
        score = actual / baseline
        satisfied = actual >= baseline
    return _scored(
        expectation,
        actual=actual,
        expected=baseline,
        rule=f"monotonic: {direction} normalized by the oracle baseline",
        score=score,
        satisfied=satisfied,
    )


def _score_relative(
    expectation: dict[str, Any], actual_metrics: dict[str, Any], baselines: dict[str, Any]
) -> dict[str, Any]:
    op = expectation.get("op")
    if op not in {"<", ">"}:
        raise ValueError("relative.op must be '<' or '>'")
    margin = _non_negative_number(expectation.get("margin_s", 0.0), "relative.margin_s")
    reference = expectation.get("reference")
    if (
        not isinstance(reference, dict)
        or reference.get("type") != "baseline"
        or not isinstance(reference.get("id"), str)
        or not reference["id"]
    ):
        raise ValueError("relative.reference must contain type='baseline' and a non-empty id")
    baseline_id = reference["id"]

    actual, unscored = _numeric_metric(expectation, actual_metrics)
    if unscored is not None:
        return unscored
    baseline, unscored = _baseline_number(expectation, baselines, baseline_id)
    if unscored is not None:
        return unscored
    assert actual is not None
    assert baseline is not None

    gap = baseline - actual if op == "<" else actual - baseline
    if margin > 0.0:
        satisfied = gap >= margin
        score = gap / margin
    else:
        satisfied = gap > 0.0
        score = 1.0 if satisfied else 0.0
    return _scored(
        expectation,
        actual=actual,
        expected=baseline,
        rule=f"relative: actual {op} baseline with margin_s={margin}; gap-scaled credit",
        score=score,
        satisfied=satisfied,
    )


def _score_set(expectation: dict[str, Any], actual_metrics: dict[str, Any]) -> dict[str, Any]:
    allowed = expectation.get("allowed")
    if not isinstance(allowed, list) or not allowed:
        raise ValueError("set.allowed must be a non-empty list of profiles")
    if any(not isinstance(profile, dict) or not profile for profile in allowed):
        raise ValueError("set.allowed must contain only non-empty profile dicts")

    actual, unscored = _metric_value(expectation, actual_metrics)
    if unscored is not None:
        return unscored
    if not isinstance(actual, dict):
        return _unscored(
            expectation,
            "invalid_metric",
            "set actual metric must be a profile dict",
            actual=actual,
        )
    satisfied = any(actual == profile for profile in allowed)
    return _scored(
        expectation,
        actual=actual,
        expected=allowed,
        rule="set: actual profile must exactly equal one allowed profile",
        score=1.0 if satisfied else 0.0,
        satisfied=satisfied,
    )
