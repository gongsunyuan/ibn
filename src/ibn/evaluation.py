from __future__ import annotations

from typing import Any

from .dataset import load_dataset
from .expectations import score_expectation
from .measurement import compute_actual_metrics, score_feasibility

SCORER_VERSION = "0.1.1"

_RESOURCE_KEYS = {
    "allocated_cpu_cores": "cpu_cores",
    "allocated_memory_gb": "memory_gb",
    "allocated_disk_gb": "disk_gb",
    "allocated_bandwidth_gbps": "bandwidth_gbps",
}


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _diagnostic(code: str, message: str, **details: Any) -> dict[str, Any]:
    return {"code": code, "message": message, **details}


def _score_expectations(
    expectations: list[dict[str, Any]],
    actual_metrics: dict[str, Any],
    baselines: dict[str, Any],
) -> list[dict[str, Any]]:
    results = []
    for expectation in expectations:
        result = score_expectation(expectation, actual_metrics, baselines)
        results.append(
            {
                "id": expectation.get("id"),
                "type": expectation["type"],
                "metric": expectation["metric"],
                "kind": expectation.get("kind", "soft"),
                "weight": expectation.get("weight", 1.0),
                **result,
            }
        )
    return results


def _hard_failed(results: list[dict[str, Any]]) -> bool:
    return any(result["kind"] == "hard" and result.get("passed") is not True for result in results)


def _weighted_score(results: list[dict[str, Any]]) -> float | None:
    weighted = [
        (result["score"], result["weight"])
        for result in results
        if result.get("score") is not None and result["weight"] > 0
    ]
    total_weight = sum(weight for _, weight in weighted)
    if total_weight == 0:
        return None
    return sum(score * weight for score, weight in weighted) / total_weight


def _intent_score(results: list[dict[str, Any]]) -> float | None:
    soft_results = [result for result in results if result["kind"] == "soft"]
    if not soft_results:
        return 0.0 if _hard_failed(results) else 1.0
    return _weighted_score(soft_results)


def _score_alternatives(
    alternatives: dict[str, Any],
    actual_metrics: dict[str, Any],
    baselines: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[dict[str, Any]]]:
    if alternatives.get("mode") != "best_match":
        raise ValueError(f"Unsupported alternatives mode: {alternatives.get('mode')}")

    diagnostics: list[dict[str, Any]] = []
    candidates = []
    for index, expectations in enumerate(alternatives.get("sets", [])):
        results = _score_expectations(expectations, actual_metrics, baselines)
        hard_failed = _hard_failed(results)
        score = None if hard_failed else _intent_score(results)
        candidates.append(
            {
                "index": index,
                "expectation_ids": [result["id"] for result in results],
                "results": results,
                "hard_failed": hard_failed,
                "score": score,
            }
        )

    eligible = [candidate for candidate in candidates if not candidate["hard_failed"]]
    if not eligible:
        diagnostics.append(
            _diagnostic("no_eligible_alternative", "No alternative interpretation is eligible.")
        )
        return [], None, diagnostics

    scored = [candidate for candidate in eligible if candidate["score"] is not None]
    if not scored:
        diagnostics.append(
            _diagnostic("alternatives_unscored", "No eligible alternative could be scored.")
        )
        return eligible[0]["results"], None, diagnostics

    chosen = max(scored, key=lambda candidate: (candidate["score"], -candidate["index"]))
    chosen_info = {
        "index": chosen["index"],
        "expectation_ids": chosen["expectation_ids"],
        "score": chosen["score"],
    }
    return chosen["results"], chosen_info, diagnostics


def _score_efficiency(
    actual_metrics: dict[str, Any],
    baselines: dict[str, Any],
    profile: dict[str, Any],
    policy: dict[str, Any],
) -> tuple[float | None, list[dict[str, Any]], list[dict[str, Any]]]:
    settings = policy.get("default_resource_efficiency", {})
    if not settings.get("enabled", False):
        return None, [], []

    try:
        baseline_resources = baselines["minimum_feasible_allocation"]["resources"]
    except KeyError:
        return (
            None,
            [],
            [
                _diagnostic(
                    "efficiency_baseline_missing",
                    "minimum_feasible_allocation is required for efficiency scoring.",
                )
            ],
        )

    components = []
    diagnostics = []
    for metric in settings.get("metrics", []):
        resource_key = _RESOURCE_KEYS.get(metric)
        if resource_key is None or resource_key not in baseline_resources:
            diagnostics.append(
                _diagnostic(
                    "efficiency_baseline_metric_missing",
                    f"Baseline resource for {metric} is missing.",
                    metric=metric,
                )
            )
            continue
        if metric not in actual_metrics:
            diagnostics.append(
                _diagnostic(
                    "efficiency_actual_metric_missing",
                    f"Actual metric {metric} is missing.",
                    metric=metric,
                )
            )
            continue

        baseline = float(baseline_resources[resource_key])
        actual = float(actual_metrics[metric])
        if baseline == 0:
            score = 1.0 if actual == 0 else 0.0
        else:
            score = _clamp(baseline / max(actual, baseline))
        components.append(
            {
                "metric": metric,
                "baseline": baseline,
                "actual": actual,
                "score": score,
                "weight": profile.get("weights", {}).get(metric, 1.0),
            }
        )

    if not components:
        return None, [], diagnostics
    total_weight = sum(component["weight"] for component in components)
    if total_weight == 0:
        return None, components, diagnostics
    score = sum(component["score"] * component["weight"] for component in components) / total_weight
    return score, components, diagnostics


def evaluate_case(
    sample: dict[str, Any],
    case: dict[str, Any],
    model: dict[str, Any],
    profile: dict[str, Any],
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate one offline decision trace against a dataset sample.

    Args:
        sample: Dataset sample containing simulate and validate blocks.
        case: Decision, optional allocation, observations, and baselines.
        model: Measurement model document used for scheduled allocations.
        profile: QoE profile document referenced by the sample.
        policy: System policy document referenced by the sample.

    Returns:
        A deterministic report with component scores, metrics, and diagnostics.
    """
    validate = sample["validate"]
    decision_type = case["decision_type"]
    baselines = case.get("baselines", {})
    diagnostics: list[dict[str, Any]] = []
    expected_behavior = validate["expected_behavior"]
    behavior_score = 1.0 if decision_type in expected_behavior["allowed"] else 0.0
    behavior_passed = behavior_score == 1.0
    if not behavior_passed:
        diagnostics.append(
            _diagnostic(
                "unexpected_behavior",
                f"Expected one of {expected_behavior['allowed']}, got {decision_type}.",
            )
        )

    report: dict[str, Any] = {
        "case_id": case.get("case_id"),
        "sample_id": sample["sample_id"],
        "scorer_version": SCORER_VERSION,
        "behavior_score": behavior_score,
        "feasibility_score": None,
        "intent_score": None,
        "efficiency_score": None,
        "overall_score": None,
        "hard_gate_pass": behavior_passed,
        "chosen_alternative": None,
        "actual_metrics": {},
        "expectation_results": [],
        "efficiency_components": [],
        "diagnostics": diagnostics,
    }

    if decision_type != "scheduled":
        if case.get("allocation") is not None:
            diagnostics.append(
                _diagnostic(
                    "non_scheduled_with_allocation",
                    "Non-scheduled decisions must not include an allocation.",
                )
            )
            report["behavior_score"] = 0.0
            report["hard_gate_pass"] = False
            report["overall_score"] = 0.0
        else:
            report["overall_score"] = 1.0 if behavior_passed else 0.0
        return report

    allocation = case.get("allocation")
    if allocation is None:
        diagnostics.append(
            _diagnostic("scheduled_without_allocation", "Scheduled decision has no allocation.")
        )
        report["behavior_score"] = 0.0
        report["hard_gate_pass"] = False
        report["overall_score"] = 0.0
        return report

    if isinstance(allocation, dict) and allocation.get("task_id") != sample["sample_id"]:
        diagnostics.append(
            _diagnostic(
                "invalid_allocation",
                f"allocation.task_id must match sample_id {sample['sample_id']!r}.",
            )
        )
        report["feasibility_score"] = 0.0
        report["hard_gate_pass"] = False
        report["overall_score"] = 0.0
        return report

    if not model:
        diagnostics.append(
            _diagnostic(
                "measurement_model_missing",
                "Scheduled evaluation requires a measurement model.",
            )
        )
        report["feasibility_score"] = 0.0
        report["hard_gate_pass"] = False
        report["overall_score"] = 0.0
        return report

    try:
        actual_metrics = compute_actual_metrics(sample, allocation, model, case.get("observed"))
    except (TypeError, ValueError) as exc:
        diagnostics.append(_diagnostic("invalid_allocation", str(exc)))
        report["feasibility_score"] = 0.0
        report["hard_gate_pass"] = False
        report["overall_score"] = 0.0
        return report

    actual_metrics["decision_type"] = decision_type
    report["actual_metrics"] = actual_metrics
    feasibility = score_feasibility(sample, actual_metrics, model)
    report["feasibility_score"] = feasibility["score"]
    diagnostics.extend(feasibility["diagnostics"])

    shared_results = _score_expectations(
        validate.get("expectations", []), actual_metrics, baselines
    )
    alternative_results: list[dict[str, Any]] = []
    if "alternatives" in validate:
        alternative_results, chosen, alternative_diagnostics = _score_alternatives(
            validate["alternatives"], actual_metrics, baselines
        )
        report["chosen_alternative"] = chosen
        diagnostics.extend(alternative_diagnostics)
        if chosen is None and not alternative_results:
            report["hard_gate_pass"] = False

    results = shared_results + alternative_results
    report["expectation_results"] = results
    intent_score = _intent_score(results)
    report["intent_score"] = intent_score

    hard_gate_passed = behavior_passed and feasibility["passed"] and not _hard_failed(results)
    if "alternatives" in validate and report["chosen_alternative"] is None:
        alternative_sets = validate["alternatives"].get("sets", [])
        if alternative_sets and not alternative_results:
            hard_gate_passed = False
    report["hard_gate_pass"] = hard_gate_passed

    if hard_gate_passed:
        efficiency_score, components, efficiency_diagnostics = _score_efficiency(
            actual_metrics, baselines, profile, policy
        )
        report["efficiency_score"] = efficiency_score
        report["efficiency_components"] = components
        diagnostics.extend(efficiency_diagnostics)
    else:
        diagnostics.append(
            _diagnostic(
                "efficiency_skipped", "Efficiency is only scored after all hard gates pass."
            )
        )

    if not hard_gate_passed:
        report["overall_score"] = 0.0
        return report

    overall_weights = profile.get("overall_score", {}).get("weights", {})
    components = []
    if intent_score is not None:
        components.append((intent_score, overall_weights.get("intent_score", 1.0), "intent_score"))
    if report["efficiency_score"] is not None:
        components.append(
            (
                report["efficiency_score"],
                overall_weights.get("efficiency_score", 0.0),
                "efficiency_score",
            )
        )
    total_weight = sum(weight for _, weight, _ in components)
    if total_weight > 0:
        report["overall_score"] = (
            sum(score * weight for score, weight, _ in components) / total_weight
        )
    elif components:
        report["overall_score"] = sum(score for score, _, _ in components) / len(components)
    else:
        diagnostics.append(_diagnostic("overall_unscored", "No component could be scored."))
    return report


def evaluate_dataset_case(bundle: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a case using its sample and registered documents in a dataset bundle."""
    sample_id = case["sample_id"]
    sample = next((item for item in bundle["samples"] if item["sample_id"] == sample_id), None)
    if sample is None:
        raise KeyError(f"Unknown sample_id: {sample_id}")

    model_name = sample["validate"]["reference"].get("measurement_model")
    model = {}
    if model_name is not None:
        model = bundle["metrics"]["measurement_models"][model_name]
    profile = bundle["qoe_profiles"]["profiles"][sample["validate"]["qoe_profile"]]
    policy = bundle["system_policies"]["policies"][sample["validate"]["system_policy"]]
    return evaluate_case(sample, case, model, profile, policy)


def evaluate_dataset_directory(data_dir: str, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Load a dataset directory and evaluate all provided cases."""
    bundle = load_dataset(data_dir)
    return [evaluate_dataset_case(bundle, case) for case in cases]
