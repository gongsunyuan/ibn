from typing import Any

from ibn.pool import Allocation, PoolSnapshot
from ibn.resources import ResourceVector
from ibn.simulation import Simulation
from ibn.task import Scenario, Task

CAP = ResourceVector(10.0, 10, 10.0, 10.0)


class FixedDecisionMaker:
    """Test stub returning a preconfigured decision per task_id."""

    def __init__(self, decisions: dict[str, Any]):
        self.decisions: dict[str, Any] = decisions

    def decide(self, task: Task, snapshot: PoolSnapshot) -> Any:
        return self.decisions.get(task.task_id)


def build_scenario() -> Scenario:
    return Scenario(
        capacity=CAP,
        tasks=[
            Task("t1", 0.0, "train a model"),
            Task("t2", 10.0, "back up the database"),
            Task("t3", 20.0, "unclear request"),
        ],
    )


def test_end_to_end():
    """Allocations are registered, undecided tasks recorded, quality produced."""
    decisions = {
        "t1": Allocation("t1", 0.0, 30.0, ResourceVector(4.0, 4, 4.0, 4.0)),
        "t2": Allocation("t2", 10.0, 50.0, ResourceVector(4.0, 4, 4.0, 4.0)),
    }
    result = Simulation(build_scenario(), FixedDecisionMaker(decisions)).run(until=100.0)

    assert [o.status for o in result.outcomes] == ["scheduled", "scheduled", "undecided"]
    assert result.end_time == 50.0
    assert [r.task_id for r in result.quality_reports] == ["t3", "t1", "t2"]

    summary = result.summary()
    assert summary["total_tasks"] == 3
    assert summary["scheduled"] == 2
    assert summary["undecided"] == 1
    assert summary["acceptance_rate"] == 2 / 3
    assert summary["peak_utilization"]["memory_gb"] == 0.8


def test_default_until_covers_all_arrivals():
    """Without `until` the run stops at the last arrival; late completions
    are still evaluated in the final sweep."""
    decisions = {
        "t1": Allocation("t1", 0.0, 30.0, ResourceVector(1.0, 1, 1.0, 1.0)),
        "t2": Allocation("t2", 10.0, 100.0, ResourceVector(1.0, 1, 1.0, 1.0)),
    }
    result = Simulation(build_scenario(), FixedDecisionMaker(decisions)).run()

    assert result.end_time == 20.0
    assert {r.task_id for r in result.quality_reports} == {"t1", "t2", "t3"}


def test_decision_sees_future_schedule():
    """A later arrival's snapshot includes earlier registered allocations."""

    class Maker:
        def __init__(self):
            self.snapshots: dict[str, PoolSnapshot] = {}

        def decide(self, task: Task, snapshot: PoolSnapshot) -> Allocation | None:
            self.snapshots[task.task_id] = snapshot
            if task.task_id == "t1":
                return Allocation("t1", 0.0, 30.0, ResourceVector(4.0, 4, 4.0, 4.0))
            return None

    maker = Maker()
    Simulation(build_scenario(), maker).run()

    snap2 = maker.snapshots["t2"]
    assert snap2.now == 10.0
    assert [a.task_id for a in snap2.future_allocations] == ["t1"]


def test_raw_decision_recorded_verbatim():
    """Non-Allocation decisions are stored as-is and marked undecided."""
    marker = object()
    result = Simulation(build_scenario(), FixedDecisionMaker({"t1": marker})).run()
    assert result.outcomes[0].decision is marker
    assert result.outcomes[0].status == "undecided"


def test_already_expired_window_evaluated_immediately():
    """An allocation ending at or before now skips the completion event."""
    decisions = {"t1": Allocation("t1", 0.0, 0.0, ResourceVector(1.0, 1, 1.0, 1.0))}
    result = Simulation(build_scenario(), FixedDecisionMaker(decisions)).run(until=0.0)
    assert result.quality_reports[0].task_id == "t1"
    assert result.pool.usage_at(0.0) == ResourceVector()


def test_empty_scenario():
    """An empty scenario runs cleanly."""
    result = Simulation(Scenario(CAP, []), FixedDecisionMaker({})).run()
    assert result.outcomes == []
    assert result.summary()["total_tasks"] == 0
