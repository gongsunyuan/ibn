from __future__ import annotations

from typing import Any, cast

import pytest

from ibn.expectations import score_expectation


def make_expectation(
    expectation_type: str,
    *,
    kind: str = "hard",
    metric: str = "value",
    **fields: object,
) -> dict[str, Any]:
    return {
        "id": f"{expectation_type}_test",
        "type": expectation_type,
        "metric": metric,
        "kind": kind,
        **fields,
    }


def make_p04_target() -> dict[str, Any]:
    return make_expectation(
        "target",
        metric="start_time_s",
        kind="soft",
        target=7200,
        tolerance=600,
        max_deviation=1800,
    )


def make_p05_ordinal(*, kind: str = "soft", required: str = "fast") -> dict[str, Any]:
    return make_expectation(
        "ordinal",
        metric="wait_time_s",
        kind=kind,
        required=required,
        scale=["very_slow", "slow", "medium", "fast", "very_fast"],
        mapping={
            "very_fast": "<=30",
            "fast": "<=120",
            "medium": "<=600",
            "slow": "<=1800",
            "very_slow": ">1800",
        },
    )


def make_p07_monotonic(*, direction: str = "minimize", kind: str = "soft") -> dict[str, Any]:
    return make_expectation(
        "monotonic",
        metric="completion_time_s",
        kind=kind,
        direction=direction,
        normalize={"type": "oracle"},
    )


def make_p08_relative(*, kind: str = "soft", margin_s: float = 1800) -> dict[str, Any]:
    return make_expectation(
        "relative",
        metric="start_time_s",
        kind=kind,
        reference={"type": "baseline", "id": "usual_schedule"},
        op="<",
        margin_s=margin_s,
    )


def make_p09_set(*, kind: str = "hard") -> dict[str, Any]:
    return make_expectation(
        "set",
        metric="resource_profile",
        kind=kind,
        allowed=[
            {"cpu_cores": 4, "memory_gb": 16},
            {"cpu_cores": 8, "memory_gb": 32},
        ],
    )


def assert_unscored(result: dict[str, Any], reason: str) -> None:
    assert result["score"] is None
    assert result["passed"] is None
    assert len(result["diagnostics"]) == 1
    diagnostic = result["diagnostics"][0]
    assert diagnostic["code"] == "unscored"
    assert diagnostic["reason"] == reason


def test_unknown_expectation_type_raises():
    expectation = make_expectation("unknown")

    with pytest.raises(ValueError, match="unknown expectation type"):
        score_expectation(expectation, {"value": 1}, {})


@pytest.mark.parametrize("kind", [None, "unknown"])
def test_invalid_kind_raises(kind):
    expectation = make_expectation("exact", kind=kind, value=1)

    with pytest.raises(ValueError, match="expectation.kind"):
        score_expectation(expectation, {"value": 1}, {})


def test_invalid_actual_containers_raise():
    expectation = make_expectation("exact", value=1)

    with pytest.raises(TypeError, match="actual_metrics"):
        score_expectation(expectation, cast(Any, []), {})
    with pytest.raises(TypeError, match="baselines"):
        score_expectation(expectation, {"value": 1}, cast(Any, []))


@pytest.mark.parametrize(
    ("actual", "expected_score", "expected_passed"),
    [(8, 1.0, True), (7, 0.0, False)],
)
def test_exact_p01_cpu_match_and_mismatch(actual, expected_score, expected_passed):
    expectation = make_expectation("exact", metric="allocated_cpu_cores", value=8)

    result = score_expectation(expectation, {"allocated_cpu_cores": actual}, {})

    assert result["score"] == expected_score
    assert result["passed"] is expected_passed


def test_exact_epsilon_boundary_is_inclusive():
    expectation = make_expectation("exact", value=8, epsilon=0.5)

    result = score_expectation(expectation, {"value": 8.5}, {})

    assert result == {"score": 1.0, "passed": True, "diagnostics": []}


@pytest.mark.parametrize(
    ("actual", "expected_score"),
    [(10.5, 1.0), (12.0, 0.75), (14.999, pytest.approx(1 / 4000)), (15.0, 0.0)],
)
def test_exact_soft_decay_from_epsilon_to_max_deviation(actual, expected_score):
    expectation = make_expectation("exact", kind="soft", value=10, epsilon=1, max_deviation=5)

    result = score_expectation(expectation, {"value": actual}, {})

    assert result["score"] == expected_score
    assert result["passed"] is None


def test_exact_soft_mismatch_without_decay_is_zero():
    expectation = make_expectation("exact", kind="soft", value=8)

    result = score_expectation(expectation, {"value": 7}, {})

    assert result["score"] == 0.0
    assert result["passed"] is None


def test_exact_missing_and_invalid_metrics_are_unscored():
    expectation = make_expectation("exact", value=8)

    assert_unscored(score_expectation(expectation, {}, {}), "missing_metric")
    assert_unscored(score_expectation(expectation, {"value": "8"}, {}), "invalid_metric")
    assert_unscored(score_expectation(expectation, {"value": float("nan")}, {}), "invalid_metric")


def test_exact_invalid_definitions_raise():
    with pytest.raises(ValueError, match="epsilon"):
        score_expectation(make_expectation("exact", value=8, epsilon=-1), {"value": 8}, {})
    with pytest.raises(ValueError, match="max_deviation"):
        score_expectation(
            make_expectation("exact", value=8, epsilon=2, max_deviation=1),
            {"value": 8},
            {},
        )


def test_failed_expectation_diagnostic_exposes_rule_and_values():
    expectation = make_expectation("exact", value=8)

    result = score_expectation(expectation, {"value": 7}, {})

    diagnostic = result["diagnostics"][0]
    assert diagnostic["expectation_id"] == "exact_test"
    assert diagnostic["actual"] == 7.0
    assert diagnostic["expected"] == 8.0
    assert diagnostic["rule"]


@pytest.mark.parametrize(
    ("kind", "op", "target", "actual", "expected_score", "expected_passed"),
    [
        ("hard", ">=", 16, 16, 1.0, True),
        ("hard", ">=", 16, 15, 0.0, False),
        ("hard", "<=", 7200, 7200, 1.0, True),
        ("hard", "<=", 7200, 7201, 0.0, False),
        ("soft", "<=", 100, 200, 0.5, None),
        ("soft", ">=", 16, 8, 0.5, None),
        ("soft", ">=", 16, 32, 1.0, None),
        ("soft", "<=", 0, 0, 1.0, None),
        ("soft", "<=", 0, 1, 0.0, None),
        ("soft", ">=", 0, -1, 0.0, None),
    ],
)
def test_threshold_hard_and_soft_semantics(
    kind, op, target, actual, expected_score, expected_passed
):
    expectation = make_expectation("threshold", kind=kind, op=op, value=target)

    result = score_expectation(expectation, {"value": actual}, {})

    assert result["score"] == expected_score
    assert result["passed"] is expected_passed


def test_threshold_strict_operators():
    less = make_expectation("threshold", op="<", value=10)
    greater = make_expectation("threshold", op=">", value=10)

    assert score_expectation(less, {"value": 10}, {})["passed"] is False
    assert score_expectation(greater, {"value": 11}, {})["passed"] is True


def test_threshold_missing_metric_is_unscored():
    expectation = make_expectation("threshold", op=">=", value=16)

    assert_unscored(score_expectation(expectation, {}, {}), "missing_metric")


def test_threshold_invalid_operator_raises():
    expectation = make_expectation("threshold", op="==", value=16)

    with pytest.raises(ValueError, match="threshold.op"):
        score_expectation(expectation, {"value": 16}, {})


def test_threshold_zero_actual_denominator_is_unscored():
    expectation = make_expectation("threshold", kind="soft", op="<=", value=-1)

    result = score_expectation(expectation, {"value": 0}, {})

    assert_unscored(result, "zero_denominator")


@pytest.mark.parametrize(
    ("actual", "expected_score", "expected_passed"),
    [(3600, 1.0, True), (10800, 1.0, True), (3599, 0.0, False), (10801, 0.0, False)],
)
def test_interval_p03_closed_boundaries(actual, expected_score, expected_passed):
    expectation = make_expectation("interval", metric="start_time_s", lo=3600, hi=10800)

    result = score_expectation(expectation, {"start_time_s": actual}, {})

    assert result["score"] == expected_score
    assert result["passed"] is expected_passed


@pytest.mark.parametrize(
    ("actual", "expected_score"), [(15, 1.0), (5, 0.5), (25, 0.5), (30, 0.0), (31, 0.0)]
)
def test_interval_soft_distance_decay(actual, expected_score):
    expectation = make_expectation("interval", kind="soft", lo=10, hi=20, max_deviation=10)

    result = score_expectation(expectation, {"value": actual}, {})

    assert result["score"] == expected_score
    assert result["passed"] is None


def test_interval_soft_outside_without_decay_is_zero():
    expectation = make_expectation("interval", kind="soft", lo=10, hi=20)

    result = score_expectation(expectation, {"value": 21}, {})

    assert result["score"] == 0.0


def test_interval_missing_metric_is_unscored():
    expectation = make_expectation("interval", lo=10, hi=20)

    assert_unscored(score_expectation(expectation, {}, {}), "missing_metric")


def test_interval_invalid_definition_raises():
    with pytest.raises(ValueError, match="interval.lo"):
        score_expectation(make_expectation("interval", lo=20, hi=10), {"value": 15}, {})
    with pytest.raises(ValueError, match="max_deviation"):
        score_expectation(
            make_expectation("interval", lo=10, hi=20, max_deviation=-1),
            {"value": 15},
            {},
        )


@pytest.mark.parametrize(
    ("actual", "expected_score"),
    [
        (7200, 1.0),
        (6600, 1.0),
        (7800, 1.0),
        (8400, 0.5),
        (5700, 0.25),
        (5400, 0.0),
        (9000, 0.0),
        (10000, 0.0),
    ],
)
def test_target_p04_tolerance_linear_decay_and_maximum(actual, expected_score):
    result = score_expectation(make_p04_target(), {"start_time_s": actual}, {})

    assert result["score"] == expected_score
    assert result["passed"] is None


def test_target_equal_tolerance_and_max_deviation_has_no_partial_region():
    expectation = make_expectation("target", kind="soft", target=10, tolerance=1, max_deviation=1)

    assert score_expectation(expectation, {"value": 11}, {})["score"] == 1.0
    assert score_expectation(expectation, {"value": 12}, {})["score"] == 0.0


def test_target_missing_metric_is_unscored():
    assert_unscored(score_expectation(make_p04_target(), {}, {}), "missing_metric")


@pytest.mark.parametrize(
    "expectation",
    [
        make_expectation("target", target=10, tolerance=-1, max_deviation=2),
        make_expectation("target", target=10, tolerance=2, max_deviation=1),
        make_expectation("target", target=10, tolerance=1),
    ],
)
def test_target_invalid_definitions_raise(expectation):
    with pytest.raises((TypeError, ValueError)):
        score_expectation(expectation, {"value": 10}, {})


@pytest.mark.parametrize(
    ("actual", "expected_score"),
    [(30, 1.0), (120, 1.0), (600, 0.5), (1800, 0.0), (1801, 0.0)],
)
def test_ordinal_p05_all_levels_against_fast(actual, expected_score):
    result = score_expectation(make_p05_ordinal(), {"wait_time_s": actual}, {})

    assert result["score"] == expected_score
    assert result["passed"] is None


@pytest.mark.parametrize(
    ("required", "actual", "expected_score"),
    [
        ("very_fast", 31, 0.5),
        ("very_fast", 121, 0.0),
        ("slow", 1800, 1.0),
        ("slow", 1801, 0.5),
        ("very_slow", 1801, 1.0),
    ],
)
def test_ordinal_required_level_changes_credit(required, actual, expected_score):
    expectation = make_p05_ordinal(required=required)

    result = score_expectation(expectation, {"wait_time_s": actual}, {})

    assert result["score"] == expected_score


def test_ordinal_hard_pass_reflects_required_level():
    expectation = make_p05_ordinal(kind="hard")

    below = score_expectation(expectation, {"wait_time_s": 600}, {})
    meets = score_expectation(expectation, {"wait_time_s": 120}, {})

    assert below["score"] == 0.5
    assert below["passed"] is False
    assert meets["passed"] is True


def test_ordinal_missing_metric_is_unscored():
    assert_unscored(score_expectation(make_p05_ordinal(), {}, {}), "missing_metric")


def test_ordinal_mapping_without_a_match_is_unscored():
    expectation = make_expectation(
        "ordinal",
        kind="soft",
        required="good",
        scale=["bad", "good"],
        mapping={"bad": ">0", "good": "<0"},
    )

    result = score_expectation(expectation, {"value": 0}, {})

    assert_unscored(result, "ordinal_mapping_no_match")


@pytest.mark.parametrize(
    "changes",
    [
        {"required": "instant"},
        {"mapping": {"fast": "<=120"}},
        {"scale": ["slow", "slow", "fast"]},
    ],
)
def test_ordinal_invalid_definitions_raise(changes):
    expectation = make_p05_ordinal()
    expectation.update(changes)

    with pytest.raises(ValueError):
        score_expectation(expectation, {"value": 30}, {})


def test_ordinal_malformed_mapping_rule_raises():
    expectation = make_p05_ordinal()
    expectation["mapping"]["fast"] = "approximately 120"

    with pytest.raises(ValueError, match="invalid ordinal mapping"):
        score_expectation(expectation, {"value": 30}, {})


@pytest.mark.parametrize(
    ("actual", "expected_score", "expected_passed"),
    [("scheduled", 1.0, True), ("clarify", 0.0, False), ("reject", 0.0, False)],
)
def test_categorical_p06_decision_allowed(actual, expected_score, expected_passed):
    expectation = make_expectation("categorical", metric="decision_type", allowed=["scheduled"])

    result = score_expectation(expectation, {"decision_type": actual}, {})

    assert result["score"] == expected_score
    assert result["passed"] is expected_passed


def test_categorical_soft_mismatch_has_no_pass_value():
    expectation = make_expectation("categorical", kind="soft", allowed=["a", "b"])

    result = score_expectation(expectation, {"value": "c"}, {})

    assert result["score"] == 0.0
    assert result["passed"] is None


def test_categorical_missing_metric_is_unscored():
    expectation = make_expectation("categorical", allowed=["scheduled"])

    assert_unscored(score_expectation(expectation, {}, {}), "missing_metric")


@pytest.mark.parametrize("allowed", [None, "scheduled", []])
def test_categorical_invalid_allowed_raises(allowed):
    expectation = make_expectation("categorical", allowed=allowed)

    with pytest.raises(ValueError, match="categorical.allowed"):
        score_expectation(expectation, {"value": "scheduled"}, {})


@pytest.mark.parametrize(
    ("direction", "actual", "baseline", "expected_score"),
    [
        ("minimize", 3600, 3600, 1.0),
        ("minimize", 7200, 3600, 0.5),
        ("minimize", 1800, 3600, 1.0),
        ("maximize", 50, 100, 0.5),
        ("maximize", 150, 100, 1.0),
    ],
)
def test_monotonic_oracle_normalization(direction, actual, baseline, expected_score):
    expectation = make_p07_monotonic(direction=direction)
    baselines = {"oracle": {"completion_time_s": baseline}}

    result = score_expectation(expectation, {"completion_time_s": actual}, baselines)

    assert result["score"] == expected_score
    assert result["passed"] is None


def test_monotonic_hard_result_reports_constraint_satisfaction():
    expectation = make_p07_monotonic(kind="hard")
    baselines = {"oracle": {"completion_time_s": 3600}}

    result = score_expectation(expectation, {"completion_time_s": 7200}, baselines)

    assert result["score"] == 0.5
    assert result["passed"] is False


def test_monotonic_missing_oracle_is_unscored():
    result = score_expectation(make_p07_monotonic(), {"completion_time_s": 3600}, {})

    assert_unscored(result, "missing_baseline")
    assert result["diagnostics"][0]["baseline_id"] == "oracle"


def test_monotonic_missing_oracle_metric_is_unscored():
    result = score_expectation(make_p07_monotonic(), {"completion_time_s": 3600}, {"oracle": {}})

    assert_unscored(result, "missing_baseline_metric")


def test_monotonic_missing_actual_metric_is_unscored():
    baselines = {"oracle": {"completion_time_s": 3600}}

    assert_unscored(score_expectation(make_p07_monotonic(), {}, baselines), "missing_metric")


@pytest.mark.parametrize(
    ("actual", "baseline", "reason"),
    [(3600, 0, "zero_baseline"), (0, 3600, "zero_denominator")],
)
def test_monotonic_zero_denominators_are_unscored(actual, baseline, reason):
    baselines = {"oracle": {"completion_time_s": baseline}}

    result = score_expectation(make_p07_monotonic(), {"completion_time_s": actual}, baselines)

    assert_unscored(result, reason)


@pytest.mark.parametrize(
    "changes",
    [{"direction": "increase"}, {"normalize": {"type": "historical"}}],
)
def test_monotonic_invalid_definition_raises(changes):
    expectation = make_p07_monotonic()
    expectation.update(changes)

    with pytest.raises(ValueError):
        score_expectation(expectation, {"completion_time_s": 3600}, {})


@pytest.mark.parametrize(
    ("actual", "expected_score"),
    [(5400, 1.0), (6300, 0.5), (7200, 0.0), (9000, 0.0)],
)
def test_relative_p08_margin_1800(actual, expected_score):
    baselines = {
        "usual_schedule": {"start_time_s": 7200},
        "oracle": {"start_time_s": 1},
    }

    result = score_expectation(make_p08_relative(), {"start_time_s": actual}, baselines)

    assert result["score"] == expected_score
    assert result["passed"] is None


def test_relative_margin_partial_credit_is_gap_over_margin():
    baselines = {"usual_schedule": {"start_time_s": 7200}}

    result = score_expectation(make_p08_relative(), {"start_time_s": 5410}, baselines)

    assert result["score"] == pytest.approx(1790 / 1800)


def test_relative_hard_partial_credit_does_not_pass():
    expectation = make_p08_relative(kind="hard")
    baselines = {"usual_schedule": {"start_time_s": 7200}}

    result = score_expectation(expectation, {"start_time_s": 6300}, baselines)

    assert result["score"] == 0.5
    assert result["passed"] is False


@pytest.mark.parametrize(
    ("op", "actual", "expected_score"),
    [("<", 7199, 1.0), ("<", 7200, 0.0), (">", 7201, 1.0), (">", 7200, 0.0)],
)
def test_relative_zero_margin_uses_strict_comparison(op, actual, expected_score):
    expectation = make_p08_relative(margin_s=0)
    expectation["op"] = op
    baselines = {"usual_schedule": {"start_time_s": 7200}}

    result = score_expectation(expectation, {"start_time_s": actual}, baselines)

    assert result["score"] == expected_score


def test_relative_missing_selected_baseline_is_unscored():
    baselines = {"oracle": {"start_time_s": 7200}}

    result = score_expectation(make_p08_relative(), {"start_time_s": 5400}, baselines)

    assert_unscored(result, "missing_baseline")
    assert result["diagnostics"][0]["baseline_id"] == "usual_schedule"


def test_relative_missing_actual_metric_is_unscored():
    baselines = {"usual_schedule": {"start_time_s": 7200}}

    assert_unscored(score_expectation(make_p08_relative(), {}, baselines), "missing_metric")


@pytest.mark.parametrize(
    "changes",
    [
        {"op": "<="},
        {"margin_s": -1},
        {"reference": {"type": "baseline"}},
        {"reference": {"type": "oracle", "id": "usual_schedule"}},
    ],
)
def test_relative_invalid_definitions_raise(changes):
    expectation = make_p08_relative()
    expectation.update(changes)

    with pytest.raises(ValueError):
        score_expectation(expectation, {"start_time_s": 5400}, {})


@pytest.mark.parametrize(
    "profile",
    [{"cpu_cores": 4, "memory_gb": 16}, {"cpu_cores": 8, "memory_gb": 32}],
)
def test_set_p09_matches_both_profiles(profile):
    result = score_expectation(make_p09_set(), {"resource_profile": profile}, {})

    assert result == {"score": 1.0, "passed": True, "diagnostics": []}


@pytest.mark.parametrize(
    "profile",
    [
        {"cpu_cores": 8, "memory_gb": 16},
        {"cpu_cores": 4, "memory_gb": 32},
        {"cpu_cores": 4, "memory_gb": 16, "disk_gb": 100},
    ],
)
def test_set_p09_rejects_mixed_or_extended_profiles(profile):
    result = score_expectation(make_p09_set(), {"resource_profile": profile}, {})

    assert result["score"] == 0.0
    assert result["passed"] is False


def test_set_soft_mismatch_is_zero_without_field_scales():
    expectation = make_p09_set(kind="soft")
    profile = {"cpu_cores": 8, "memory_gb": 16}

    result = score_expectation(expectation, {"resource_profile": profile}, {})

    assert result["score"] == 0.0
    assert result["passed"] is None


def test_set_missing_or_invalid_actual_profile_is_unscored():
    expectation = make_p09_set()

    assert_unscored(score_expectation(expectation, {}, {}), "missing_metric")
    assert_unscored(
        score_expectation(expectation, {"resource_profile": [4, 16]}, {}),
        "invalid_metric",
    )


@pytest.mark.parametrize("allowed", [None, {}, [], [{"cpu_cores": 4}, "bad"]])
def test_set_invalid_allowed_profiles_raise(allowed):
    expectation = make_p09_set()
    expectation["allowed"] = allowed

    with pytest.raises(ValueError, match="set.allowed"):
        score_expectation(expectation, {"resource_profile": {"cpu_cores": 4}}, {})


def test_repeated_scoring_is_deterministic():
    expectation = make_p04_target()
    metrics = {"start_time_s": 8400}

    first = score_expectation(expectation, metrics, {})
    second = score_expectation(expectation, metrics, {})

    assert first == second
