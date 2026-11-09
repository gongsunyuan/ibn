from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ibn.dataset import load_dataset, validate_dataset
from ibn.evaluation import evaluate_dataset_case

DATA_DIR = Path(__file__).parents[1] / "data"
FIXTURE_PATH = Path(__file__).parent / "fixtures" / "evaluation_cases.json"
CASES = {
    case["case_id"]: case for case in json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["cases"]
}


@pytest.fixture(scope="module")
def bundle():
    return load_dataset(DATA_DIR)


def evaluate(bundle, case_id):
    return evaluate_dataset_case(bundle, CASES[case_id])


def test_dataset_bundle_is_valid(bundle):
    assert validate_dataset(bundle) == []


def test_p02_low_resource_passes_everything(bundle):
    report = evaluate(bundle, "P02_low_resource_pass")
    assert report["behavior_score"] == 1.0
    assert report["feasibility_score"] == 1.0
    assert report["intent_score"] == 1.0
    assert report["efficiency_score"] == 1.0
    assert report["overall_score"] == 1.0
    assert report["actual_metrics"]["completion_time_s"] == 14400.0
    assert report["hard_gate_pass"] is True


def test_p02_timeout_fails_hard_gate(bundle):
    report = evaluate(bundle, "P02_timeout")
    assert report["feasibility_score"] == 1.0
    assert report["intent_score"] == 0.0
    assert report["overall_score"] == 0.0
    assert report["efficiency_score"] is None
    assert report["hard_gate_pass"] is False


def test_p02_memory_shortage_is_infeasible(bundle):
    report = evaluate(bundle, "P02_infeasible_memory")
    assert report["feasibility_score"] == pytest.approx(0.75)
    assert report["overall_score"] == 0.0
    assert report["hard_gate_pass"] is False


def test_p02_more_resources_only_reduce_efficiency(bundle):
    report = evaluate(bundle, "P02_high_resource_pass")
    assert report["intent_score"] == 1.0
    assert report["efficiency_score"] == pytest.approx(0.5466666667)
    assert report["overall_score"] == pytest.approx(0.9093333333)
    assert report["hard_gate_pass"] is True


def test_p13_best_match_selects_completion(bundle):
    report = evaluate(bundle, "P13_completion_best")
    assert report["chosen_alternative"]["index"] == 1
    assert report["intent_score"] == 1.0
    assert report["overall_score"] == 1.0
    assert report["efficiency_score"] is None


def test_p13_best_match_selects_wait(bundle):
    report = evaluate(bundle, "P13_wait_best")
    assert report["chosen_alternative"]["index"] == 0
    assert report["intent_score"] == 1.0
    assert report["overall_score"] == 1.0
    assert report["actual_metrics"]["completion_time_s"] == 8800.0


@pytest.mark.parametrize("case_id", ["P10_clarify_correct", "P11_reject_correct"])
def test_clarify_and_reject_do_not_score_efficiency(bundle, case_id):
    report = evaluate(bundle, case_id)
    assert report["behavior_score"] == 1.0
    assert report["overall_score"] == 1.0
    assert report["efficiency_score"] is None


def test_p04_target_partial_score(bundle):
    report = evaluate(bundle, "P04_target_partial")
    assert report["intent_score"] == pytest.approx(0.5)
    assert report["overall_score"] == pytest.approx(0.5)
    assert report["actual_metrics"]["completion_time_s"] == 11600.0


def test_p08_relative_margin_does_not_trigger_hard_gate(bundle):
    report = evaluate(bundle, "P08_relative_margin_fail")
    assert report["intent_score"] == 0.0
    assert report["overall_score"] == 0.0
    assert report["hard_gate_pass"] is True


def test_p07_monotonic_score_and_missing_efficiency_baseline(bundle):
    report = evaluate(bundle, "P07_monotonic_half")
    assert report["intent_score"] == pytest.approx(0.5)
    assert report["efficiency_score"] is None
    assert report["overall_score"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "case_id",
    [
        "P06_memory_quota_fail",
        "P01_exact_fail",
        "P09_set_fail",
        "P03_start_before_window",
        "P12_bandwidth_floor_fail",
        "P14_cpu_floor_fail",
    ],
)
def test_explicit_hard_failures_produce_zero_overall(bundle, case_id):
    report = evaluate(bundle, case_id)
    assert report["overall_score"] == 0.0
    assert report["hard_gate_pass"] is False


def test_p05_ordinal_one_level_down(bundle):
    report = evaluate(bundle, "P05_ordinal_one_level_down")
    assert report["intent_score"] == pytest.approx(0.5)
    assert report["overall_score"] == pytest.approx(0.5)
    assert report["hard_gate_pass"] is True


def test_scheduled_without_allocation_is_invalid(bundle):
    case = {
        "case_id": "scheduled_none",
        "sample_id": "P02",
        "decision_type": "scheduled",
        "allocation": None,
    }
    report = evaluate_dataset_case(bundle, case)
    assert report["behavior_score"] == 0.0
    assert report["overall_score"] == 0.0


def test_invalid_allocation_returns_diagnostic(bundle):
    case = {
        "case_id": "invalid_allocation",
        "sample_id": "P02",
        "decision_type": "scheduled",
        "allocation": {
            "task_id": "P02",
            "start": 0.0,
            "end": 10.0,
            "resources": {
                "memory_gb": -1.0,
                "cpu_cores": 4,
                "bandwidth_gbps": 2.0,
                "disk_gb": 220.0,
            },
        },
    }
    report = evaluate_dataset_case(bundle, case)
    assert report["overall_score"] == 0.0
    assert any(item["code"] == "invalid_allocation" for item in report["diagnostics"])


def test_wrong_scheduled_behavior_without_measurement_model(bundle):
    case = {
        "case_id": "P10_wrong_scheduled",
        "sample_id": "P10",
        "decision_type": "scheduled",
        "allocation": {
            "task_id": "P10",
            "start": 0.0,
            "end": 1.0,
            "resources": {"memory_gb": 1.0, "cpu_cores": 1, "bandwidth_gbps": 1.0, "disk_gb": 1.0},
        },
    }
    report = evaluate_dataset_case(bundle, case)
    assert report["overall_score"] == 0.0
    assert any(item["code"] == "measurement_model_missing" for item in report["diagnostics"])


def test_scoring_is_deterministic(bundle):
    first = evaluate(bundle, "P02_low_resource_pass")
    second = evaluate(bundle, "P02_low_resource_pass")
    assert first == second


def test_unknown_sample_is_rejected(bundle):
    with pytest.raises(KeyError):
        evaluate_dataset_case(bundle, {"sample_id": "unknown", "decision_type": "reject"})


def test_missing_allocation_resources_return_diagnostic(bundle):
    case = deepcopy(CASES["P02_low_resource_pass"])
    del case["allocation"]["resources"]

    report = evaluate_dataset_case(bundle, case)

    assert report["overall_score"] == 0.0
    assert report["feasibility_score"] == 0.0
    assert report["hard_gate_pass"] is False
    assert any(
        item["code"] == "invalid_allocation" and "resources" in item["message"]
        for item in report["diagnostics"]
    )


def test_allocation_task_id_must_match_sample(bundle):
    case = deepcopy(CASES["P02_low_resource_pass"])
    case["allocation"]["task_id"] = "P01"

    report = evaluate_dataset_case(bundle, case)

    assert report["overall_score"] == 0.0
    assert report["feasibility_score"] == 0.0
    assert report["hard_gate_pass"] is False
    assert any(
        item["code"] == "invalid_allocation" and "task_id" in item["message"]
        for item in report["diagnostics"]
    )


@pytest.mark.parametrize("case_id", ["P10_clarify_correct", "P11_reject_correct"])
def test_non_scheduled_decision_with_allocation_is_invalid(bundle, case_id):
    case = deepcopy(CASES[case_id])
    case["allocation"] = deepcopy(CASES["P02_low_resource_pass"]["allocation"])
    case["allocation"]["task_id"] = case["sample_id"]

    report = evaluate_dataset_case(bundle, case)

    assert report["behavior_score"] == 0.0
    assert report["overall_score"] == 0.0
    assert report["hard_gate_pass"] is False
    assert any(item["code"] == "non_scheduled_with_allocation" for item in report["diagnostics"])
