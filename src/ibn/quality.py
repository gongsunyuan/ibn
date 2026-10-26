from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .pool import Allocation, TimelinePool
from .task import Task


@dataclass
class QualityReport:
    """The outcome quality of one task; the real metrics are future work.

    Attributes:
        task_id: The evaluated task.
        allocation: The registered allocation, or None if undecided.
        extra: Free-form fields for the future ground-truth model.
    """

    task_id: str
    allocation: Allocation | None
    extra: dict[str, Any] = field(default_factory=dict)  # pyright: ignore[reportExplicitAny]


class QualityModel(Protocol):
    """Scores how well an allocation satisfies the task's implicit metrics."""

    def evaluate(
        self, task: Task, allocation: Allocation | None, pool: TimelinePool
    ) -> QualityReport: ...


class NaiveQualityModel:
    """Placeholder quality model echoing the allocation basics."""

    def evaluate(
        self, task: Task, allocation: Allocation | None, pool: TimelinePool
    ) -> QualityReport:
        return QualityReport(task_id=task.task_id, allocation=allocation)
