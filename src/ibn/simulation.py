from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .events import EventQueue, VirtualClock
from .pool import Allocation, TimelinePool
from .quality import NaiveQualityModel, QualityModel, QualityReport
from .scheduler import DecisionMaker
from .task import Scenario, Task

STATUS_SCHEDULED = "scheduled"
STATUS_UNDECIDED = "undecided"


@dataclass
class TaskOutcome:
    """What happened to one task during the simulation.

    Attributes:
        task: The original task.
        decision: The raw value returned by the decision maker.
        status: ``"scheduled"`` if the decision was an Allocation,
            else ``"undecided"``.
        allocation: The registered allocation, if any.
    """

    task: Task
    decision: Any
    status: str
    allocation: Allocation | None


@dataclass
class SimulationResult:
    """Everything the simulation produced."""

    end_time: float
    outcomes: list[TaskOutcome]
    quality_reports: list[QualityReport]
    pool: TimelinePool

    def peak_utilization(self) -> dict[str, float]:
        """Per-dimension peak utilization over the simulated timeline."""
        times = {a.start for a in self.pool.allocations if a.start <= self.end_time}
        peak: dict[str, float] = {}
        for time in sorted(times):
            for name, value in self.pool.utilization_at(time).items():
                peak[name] = max(peak.get(name, 0.0), value)
        return peak

    def summary(self) -> dict[str, Any]:
        """Aggregate statistics over the run."""
        total = len(self.outcomes)
        scheduled = sum(1 for o in self.outcomes if o.status == STATUS_SCHEDULED)
        return {
            "end_time": self.end_time,
            "total_tasks": total,
            "scheduled": scheduled,
            "undecided": total - scheduled,
            "acceptance_rate": scheduled / total if total else 0.0,
            "peak_utilization": self.peak_utilization(),
        }


class Simulation:
    """Discrete-event simulation over a scenario.

    At each task arrival the decision maker is consulted with a pool
    snapshot. An ``Allocation`` return value is registered on the pool and
    evaluated on completion; anything else marks the task as undecided.
    """

    def __init__(
        self,
        scenario: Scenario,
        decision_maker: DecisionMaker,
        quality_model: QualityModel | None = None,
    ):
        self.scenario: Scenario = scenario
        self.decision_maker: DecisionMaker = decision_maker
        self.quality_model: QualityModel = quality_model or NaiveQualityModel()

    def run(self, until: float | None = None) -> SimulationResult:
        """Advance virtual time through all arrivals and the observed completions.

        Args:
            until: Virtual time to stop at; defaults to the last arrival time.
                Completions beyond ``until`` are still evaluated in a final
                sweep.

        Returns:
            The simulation result.
        """
        pool = TimelinePool(self.scenario.capacity)
        clock = VirtualClock()
        queue = EventQueue()
        outcomes: list[TaskOutcome] = []
        reports: list[QualityReport] = []

        def on_completion(task: Task, allocation: Allocation | None) -> None:
            reports.append(self.quality_model.evaluate(task, allocation, pool))

        def on_arrival(task: Task) -> None:
            decision = self.decision_maker.decide(task, pool.snapshot(clock.now))
            if isinstance(decision, Allocation):
                pool.register(decision)
                outcomes.append(TaskOutcome(task, decision, STATUS_SCHEDULED, decision))
                if decision.end > clock.now:
                    queue.schedule(decision.end, lambda: on_completion(task, decision))
                else:
                    on_completion(task, decision)
            else:
                outcomes.append(TaskOutcome(task, decision, STATUS_UNDECIDED, None))
                on_completion(task, None)

        for task in self.scenario.tasks:
            queue.schedule(task.arrival_time, lambda t=task: on_arrival(t))

        if until is None:
            until = max((t.arrival_time for t in self.scenario.tasks), default=0.0)

        while queue and queue.next_time <= until:
            time, callback = queue.pop()
            clock.advance_to(time)
            callback()

        evaluated = {report.task_id for report in reports}
        for outcome in outcomes:
            if outcome.allocation is not None and outcome.task.task_id not in evaluated:
                on_completion(outcome.task, outcome.allocation)

        return SimulationResult(
            end_time=clock.now,
            outcomes=outcomes,
            quality_reports=reports,
            pool=pool,
        )
