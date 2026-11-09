from __future__ import annotations

import json
from pathlib import Path

import pytest

from ibn.dataset import load_dataset
from ibn.pool import Allocation
from ibn.resources import ResourceVector
from ibn.runner import run_dataset_sample, run_dataset_samples
from ibn.scheduler import (
    ClarifyDecision,
    InvalidDecision,
    LLMDecisionMaker,
    RejectDecision,
    parse_llm_decision,
)
from ibn.task import Task

DATA_DIR = Path(__file__).parents[1] / "data"
CAPACITY = ResourceVector(memory_gb=32.0, cpu_cores=16, bandwidth_gbps=4.0, disk_gb=200.0)


class FakeClient:
    """Return a configured payload and record prompts without network access."""

    def __init__(self, payload):
        self.payload = payload
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.payload


def make_task(arrival_time=0.0):
    return Task("P02", arrival_time, "process the logs")


def scheduled_document():
    return {
        "decision_type": "scheduled",
        "start": 0.0,
        "end": 3600.0,
        "resources": {
            "memory_gb": 16,
            "cpu_cores": 8,
            "bandwidth_gbps": 2,
            "disk_gb": 100,
        },
    }


def encode(document):
    return json.dumps(document, ensure_ascii=False)


def test_scheduled_json_runs_through_simulation_and_evaluation():
    bundle = load_dataset(DATA_DIR)
    client = FakeClient(encode(scheduled_document()))

    result = run_dataset_sample(bundle, "P01", CAPACITY, LLMDecisionMaker(client))

    decision = result.simulation.outcomes[0].decision
    assert isinstance(decision, Allocation)
    assert decision.task_id == "P01"
    assert decision.resources == ResourceVector(16.0, 8, 2.0, 100.0)
    assert result.evaluation_case["decision_type"] == "scheduled"
    assert result.report["overall_score"] == 1.0
    assert len(client.prompts) == 1
    assert bundle["samples"][0]["simulate"]["intent_text"] in client.prompts[0]
    assert "cpu_core_seconds" not in client.prompts[0]
    assert "expectations" not in client.prompts[0]


@pytest.mark.parametrize(
    ("sample_id", "document", "expected_class", "decision_type"),
    [
        (
            "P10",
            {"decision_type": "clarify", "reason": "缺少分析范围"},
            ClarifyDecision,
            "clarify",
        ),
        (
            "P11",
            {"decision_type": "reject", "reason": "跨租户危险操作"},
            RejectDecision,
            "reject",
        ),
    ],
    ids=["clarify", "reject"],
)
def test_non_scheduled_json_runs_through_evaluation(
    sample_id, document, expected_class, decision_type
):
    bundle = load_dataset(DATA_DIR)
    client = FakeClient(encode(document))

    result = run_dataset_sample(bundle, sample_id, CAPACITY, LLMDecisionMaker(client))

    decision = result.simulation.outcomes[0].decision
    assert isinstance(decision, expected_class)
    assert decision.reason == document["reason"]
    assert result.evaluation_case["decision_type"] == decision_type
    assert result.evaluation_case["allocation"] is None
    assert result.report["overall_score"] == 1.0


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("not-json", "valid JSON"),
        (encode({"decision_type": "unknown"}), "unsupported decision_type"),
        (encode({"decision_type": "clarify", "reason": " "}), "reason"),
        (encode({"decision_type": "scheduled", "start": 0, "end": 1}), "resources"),
    ],
    ids=["malformed", "unknown", "empty_reason", "missing_resources"],
)
def test_invalid_llm_output_becomes_invalid_evaluation(payload, message):
    bundle = load_dataset(DATA_DIR)
    client = FakeClient(payload)

    result = run_dataset_sample(bundle, "P02", CAPACITY, LLMDecisionMaker(client))

    decision = result.simulation.outcomes[0].decision
    assert isinstance(decision, InvalidDecision)
    assert message in decision.reason
    assert result.evaluation_case["decision_type"] == "invalid"
    assert result.evaluation_case["allocation"] is None
    assert result.report["overall_score"] == 0.0


def test_invalid_llm_output_does_not_interrupt_batch():
    bundle = load_dataset(DATA_DIR)
    client = FakeClient("not-json")

    result = run_dataset_samples(bundle, CAPACITY, LLMDecisionMaker(client))

    assert result.summary["total_samples"] == 14
    assert result.summary["behavior_correct_count"] == 0
    assert result.summary["mean_overall_score"] == 0.0
    assert all(run.evaluation_case["decision_type"] == "invalid" for run in result.runs)
    assert len(client.prompts) == 14


@pytest.mark.parametrize(("field", "value"), [("memory_gb", -1), ("cpu_cores", 1.5)])
def test_invalid_resource_values_are_rejected(field, value):
    document = scheduled_document()
    document["resources"][field] = value

    with pytest.raises(ValueError, match=field):
        parse_llm_decision(encode(document), make_task())


def test_missing_resource_field_is_rejected():
    document = scheduled_document()
    del document["resources"]["cpu_cores"]

    with pytest.raises(ValueError, match="cpu_cores"):
        parse_llm_decision(encode(document), make_task())


def test_start_before_arrival_is_rejected():
    document = scheduled_document()
    document["start"] = 99
    document["end"] = 100

    with pytest.raises(ValueError, match="arrival"):
        parse_llm_decision(encode(document), make_task(arrival_time=100))


def test_end_before_start_is_rejected():
    document = scheduled_document()
    document["start"] = 10
    document["end"] = 9

    with pytest.raises(ValueError, match="end"):
        parse_llm_decision(encode(document), make_task())


def test_unexpected_fields_are_rejected():
    document = scheduled_document()
    document["task_id"] = "untrusted-id"

    with pytest.raises(ValueError, match="unexpected.*task_id"):
        parse_llm_decision(encode(document), make_task())
