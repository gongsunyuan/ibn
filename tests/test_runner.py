from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from ibn.dataset import load_dataset
from ibn.evaluation import evaluate_dataset_case
from ibn.pool import Allocation
from ibn.resources import ResourceVector
from ibn.runner import run_dataset_sample, run_dataset_samples
from ibn.scheduler import ClarifyDecision, RejectDecision

DATA_DIR = Path(__file__).parents[1] / "data"
CAPACITY = ResourceVector(memory_gb=32.0, cpu_cores=16, bandwidth_gbps=4.0, disk_gb=200.0)
P01_ALLOCATION = Allocation(
    task_id="P01",
    start=0.0,
    end=3600.0,
    resources=ResourceVector(memory_gb=16.0, cpu_cores=8, bandwidth_gbps=2.0, disk_gb=100.0),
)


class FixedDecisionMaker:
    """Return one configured decision and retain the task seen by the decider."""

    def __init__(self, decision):
        self.decision = decision
        self.task = None

    def decide(self, task, snapshot):
        self.task = task
        return self.decision


class MappingDecisionMaker:
    """Return configured decisions by task ID."""

    def __init__(self, decisions):
        self.decisions = decisions

    def decide(self, task, snapshot):
        return self.decisions.get(task.task_id)


@pytest.fixture(scope="module")
def bundle():
    return load_dataset(DATA_DIR)


def make_p01_case():
    return {
        "case_id": "P01_simulation",
        "sample_id": "P01",
        "decision_type": "scheduled",
        "allocation": {
            "task_id": "P01",
            "start": 0.0,
            "end": 3600.0,
            "resources": {
                "memory_gb": 16.0,
                "cpu_cores": 8,
                "bandwidth_gbps": 2.0,
                "disk_gb": 100.0,
            },
        },
    }


def run_p01(bundle, decision=P01_ALLOCATION, baselines=None):
    return run_dataset_sample(
        bundle,
        "P01",
        CAPACITY,
        FixedDecisionMaker(decision),
        baselines=baselines,
    )


def test_p01_runs_through_simulation_and_offline_evaluation(bundle):
    result = run_p01(bundle)

    outcome = result.simulation.outcomes[0]
    assert outcome.status == "scheduled"
    assert outcome.task.task_id == "P01"
    assert outcome.task.arrival_time == 0.0
    assert outcome.task.intent_text == bundle["samples"][0]["simulate"]["intent_text"]
    assert outcome.task.profile is None
    assert result.simulation.summary()["scheduled"] == 1
    assert result.simulation.summary()["undecided"] == 0

    report = result.report
    assert report["actual_metrics"]["completion_time_s"] == 3600.0
    assert report["behavior_score"] == 1.0
    assert report["feasibility_score"] == 1.0
    assert report["intent_score"] == 1.0
    assert report["hard_gate_pass"] is True
    assert report["overall_score"] == 1.0
    assert report["efficiency_score"] is None
    assert any(item["code"] == "efficiency_baseline_missing" for item in report["diagnostics"])


def test_runner_reuses_the_existing_evaluator_without_changing_results(bundle):
    result = run_p01(bundle)
    expected_case = make_p01_case()

    assert result.evaluation_case == expected_case
    assert result.report == evaluate_dataset_case(bundle, expected_case)


@pytest.mark.parametrize("decision", [None, {"type": "clarify"}], ids=["none", "mapping"])
def test_unknown_decisions_are_invalid_for_p01(bundle, decision):
    result = run_p01(bundle, decision=decision)

    outcome = result.simulation.outcomes[0]
    assert outcome.status == "undecided"
    assert outcome.decision is decision
    assert result.evaluation_case["decision_type"] == "invalid"
    assert result.evaluation_case["allocation"] is None
    assert result.report["overall_score"] == 0.0


@pytest.mark.parametrize(
    ("sample_id", "decision", "decision_type"),
    [
        ("P10", ClarifyDecision("Analysis scope is unclear."), "clarify"),
        ("P11", RejectDecision("Cross-tenant destructive operation."), "reject"),
    ],
    ids=["clarify", "reject"],
)
def test_non_scheduled_decisions_run_through_evaluator(bundle, sample_id, decision, decision_type):
    result = run_dataset_sample(bundle, sample_id, CAPACITY, FixedDecisionMaker(decision))

    outcome = result.simulation.outcomes[0]
    assert outcome.status == "undecided"
    assert outcome.decision is decision
    assert result.evaluation_case == {
        "case_id": f"{sample_id}_simulation",
        "sample_id": sample_id,
        "decision_type": decision_type,
        "allocation": None,
    }
    assert result.report["behavior_score"] == 1.0
    assert result.report["hard_gate_pass"] is True
    assert result.report["overall_score"] == 1.0
    assert result.report["feasibility_score"] is None
    assert result.report["efficiency_score"] is None
    assert result.report["diagnostics"] == []


def test_supplied_baselines_are_passed_to_the_evaluator(bundle):
    baselines = {"oracle": {"completion_time_s": 1800.0}}

    result = run_p01(bundle, baselines=baselines)

    assert result.evaluation_case["baselines"] == baselines


def test_run_does_not_mutate_the_dataset_or_baselines(bundle):
    original_bundle = deepcopy(bundle)
    baselines = {"oracle": {"completion_time_s": 1800.0}}
    original_baselines = deepcopy(baselines)

    run_p01(bundle, baselines=baselines)

    assert bundle == original_bundle
    assert baselines == original_baselines


def test_batch_runs_all_samples_and_summarizes(bundle):
    decisions = {
        "P01": P01_ALLOCATION,
        "P10": ClarifyDecision("Analysis scope is unclear."),
        "P11": RejectDecision("Cross-tenant destructive operation."),
    }

    result = run_dataset_samples(bundle, CAPACITY, MappingDecisionMaker(decisions))

    expected_ids = [f"P{index:02d}" for index in range(1, 15)]
    assert [run.evaluation_case["sample_id"] for run in result.runs] == expected_ids
    assert [entry["sample_id"] for entry in result.summary["samples"]] == expected_ids
    assert result.summary["total_samples"] == 14
    assert result.summary["behavior_correct_count"] == 3
    assert result.summary["hard_gate_passed_count"] == 3
    assert result.summary["scored_sample_count"] == 14
    assert result.summary["mean_overall_score"] == pytest.approx(3 / 14)

    entries = {entry["sample_id"]: entry for entry in result.summary["samples"]}
    assert entries["P01"]["actual_behavior"] == "scheduled"
    assert entries["P10"]["actual_behavior"] == "clarify"
    assert entries["P11"]["actual_behavior"] == "reject"
    assert entries["P02"]["expected_behavior"] == "scheduled"
    assert entries["P02"]["actual_behavior"] == "invalid"
    assert len({id(run.simulation.pool) for run in result.runs}) == 14
    json.dumps(result.summary)


def test_batch_passes_baselines_by_sample_without_mutating_inputs(bundle):
    original_bundle = deepcopy(bundle)
    baselines_by_sample = {"P01": {"oracle": {"completion_time_s": 1800.0}}}
    original_baselines = deepcopy(baselines_by_sample)

    result = run_dataset_samples(
        bundle,
        CAPACITY,
        MappingDecisionMaker({}),
        baselines_by_sample=baselines_by_sample,
    )

    assert result.runs[0].evaluation_case["baselines"] == baselines_by_sample["P01"]
    assert all("baselines" not in run.evaluation_case for run in result.runs[1:])
    assert bundle == original_bundle
    assert baselines_by_sample == original_baselines
