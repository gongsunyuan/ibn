from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .evaluation import evaluate_dataset_case
from .pool import Allocation
from .resources import ResourceVector
from .scheduler import ClarifyDecision, DecisionMaker, RejectDecision
from .simulation import Simulation, SimulationResult
from .task import Scenario, Task


@dataclass
class SampleRunResult:
    """Outputs from one connected simulation and offline evaluation run.

    Attributes:
        simulation: The original simulation result, including raw decisions.
        evaluation_case: The plain-dictionary case sent to the offline evaluator.
        report: The report returned by the offline evaluator.
    """

    simulation: SimulationResult
    evaluation_case: dict[str, Any]
    report: dict[str, Any]


@dataclass
class DatasetRunResult:
    """Detailed per-sample runs and their JSON-serializable summary.

    Attributes:
        runs: Individual sample results in dataset order.
        summary: Aggregate counts, mean score, and per-sample result summaries.
    """

    runs: list[SampleRunResult]
    summary: dict[str, Any]


def _sample_to_scenario(sample: dict[str, Any], capacity: ResourceVector) -> Scenario:
    """Build a one-task scenario without exposing validation data to the decider."""
    simulate = sample["simulate"]
    task = Task(
        task_id=sample["sample_id"],
        arrival_time=simulate["arrival_time_s"],
        intent_text=simulate["intent_text"],
    )
    return Scenario(capacity=capacity, tasks=[task])


def _allocation_to_dict(allocation: Allocation) -> dict[str, Any]:
    """Convert an allocation to the evaluation case representation."""
    resources = allocation.resources
    return {
        "task_id": allocation.task_id,
        "start": allocation.start,
        "end": allocation.end,
        "resources": {
            "memory_gb": resources.memory_gb,
            "cpu_cores": resources.cpu_cores,
            "bandwidth_gbps": resources.bandwidth_gbps,
            "disk_gb": resources.disk_gb,
        },
    }


def _evaluation_case_from_decision(
    sample_id: str,
    decision: Any,
    baselines: dict[str, Any] | None,
) -> dict[str, Any]:
    """Convert a raw simulation decision to an offline evaluation case."""
    evaluation_case: dict[str, Any] = {
        "case_id": f"{sample_id}_simulation",
        "sample_id": sample_id,
    }
    if isinstance(decision, Allocation):
        evaluation_case.update(
            decision_type="scheduled",
            allocation=_allocation_to_dict(decision),
        )
    elif isinstance(decision, ClarifyDecision):
        evaluation_case.update(decision_type="clarify", allocation=None)
    elif isinstance(decision, RejectDecision):
        evaluation_case.update(decision_type="reject", allocation=None)
    else:
        evaluation_case.update(decision_type="invalid", allocation=None)
    if baselines is not None:
        evaluation_case["baselines"] = baselines
    return evaluation_case


def run_dataset_sample(
    bundle: dict[str, Any],
    sample_id: str,
    capacity: ResourceVector,
    decision_maker: DecisionMaker,
    *,
    baselines: dict[str, Any] | None = None,
) -> SampleRunResult:
    """Run one dataset sample through simulation and the existing offline evaluator.

    Each call uses a fresh one-task scenario and resource pool. Only the sample ID
    and public simulation fields are exposed through the task. Allocation, clarification,
    and rejection decisions are converted explicitly. Unknown values are marked invalid;
    raw decisions remain available in the simulation result.

    Args:
        bundle: Dataset bundle returned by :func:`load_dataset`.
        sample_id: ID of the sample to run.
        capacity: Capacity of the fresh resource pool.
        decision_maker: Decision point consulted when the task arrives.
        baselines: Optional baseline records passed to the evaluator. No baselines
            are derived automatically.

    Returns:
        The simulation result, converted evaluation case, and evaluation report.

    Raises:
        KeyError: If ``sample_id`` is not present in the dataset bundle.
    """
    sample = next((item for item in bundle["samples"] if item["sample_id"] == sample_id), None)
    if sample is None:
        raise KeyError(f"Unknown sample_id: {sample_id}")

    scenario = _sample_to_scenario(sample, capacity)
    simulation = Simulation(scenario, decision_maker).run()
    outcome = simulation.outcomes[0]
    evaluation_case = _evaluation_case_from_decision(sample_id, outcome.decision, baselines)
    report = evaluate_dataset_case(bundle, evaluation_case)
    return SampleRunResult(
        simulation=simulation,
        evaluation_case=evaluation_case,
        report=report,
    )


def _summarize_runs(runs: list[SampleRunResult], samples: list[dict[str, Any]]) -> dict[str, Any]:
    expected_behaviors = {
        sample["sample_id"]: sample["validate"]["expected_behavior"]["preferred"]
        for sample in samples
    }
    sample_summaries = []
    for run in runs:
        report = run.report
        sample_id = run.evaluation_case["sample_id"]
        sample_summaries.append(
            {
                "sample_id": sample_id,
                "expected_behavior": expected_behaviors[sample_id],
                "actual_behavior": run.evaluation_case["decision_type"],
                "behavior_score": report["behavior_score"],
                "hard_gate_pass": report["hard_gate_pass"],
                "overall_score": report["overall_score"],
                "diagnostics": report["diagnostics"],
            }
        )

    scores: list[float] = [
        float(run.report["overall_score"])
        for run in runs
        if run.report["overall_score"] is not None
    ]
    return {
        "total_samples": len(runs),
        "behavior_correct_count": sum(run.report["behavior_score"] == 1.0 for run in runs),
        "hard_gate_passed_count": sum(run.report["hard_gate_pass"] is True for run in runs),
        "scored_sample_count": len(scores),
        "mean_overall_score": sum(scores) / len(scores) if scores else None,
        "samples": sample_summaries,
    }


def run_dataset_samples(
    bundle: dict[str, Any],
    capacity: ResourceVector,
    decision_maker: DecisionMaker,
    *,
    baselines_by_sample: dict[str, dict[str, Any]] | None = None,
) -> DatasetRunResult:
    """Run all dataset samples through independent simulations and evaluations.

    Args:
        bundle: Dataset bundle returned by :func:`load_dataset`.
        capacity: Capacity of each fresh per-sample resource pool.
        decision_maker: Decision point consulted for each sample.
        baselines_by_sample: Optional baseline records keyed by sample ID. No baselines
            are derived automatically.

    Returns:
        Individual sample results in dataset order and a JSON-serializable summary.
    """
    baseline_map = {} if baselines_by_sample is None else baselines_by_sample
    runs: list[SampleRunResult] = []
    for sample in bundle["samples"]:
        sample_id = sample["sample_id"]
        runs.append(
            run_dataset_sample(
                bundle,
                sample_id,
                capacity,
                decision_maker,
                baselines=baseline_map.get(sample_id),
            )
        )
    return DatasetRunResult(runs=runs, summary=_summarize_runs(runs, bundle["samples"]))
