from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .resources import ResourceVector


@dataclass(frozen=True)
class Task:
    """A task arriving at the pool, described only by natural-language intent.

    Attributes:
        task_id: Unique identifier.
        arrival_time: Virtual time (seconds) at which the task arrives.
        intent_text: Natural-language description of what the user wants.
        profile: Opaque placeholder for the hidden quality metrics; the
            ground-truth modeling is future work.
    """

    task_id: str
    arrival_time: float
    intent_text: str
    profile: Any = None


@dataclass
class Scenario:
    """A simulation scenario: pool capacity plus the sequence of task arrivals."""

    capacity: ResourceVector
    tasks: list[Task]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        """Build a scenario from a parsed JSON-like dict."""
        capacity = ResourceVector(**data["capacity"])
        tasks = [Task(**task) for task in data["tasks"]]
        return cls(capacity=capacity, tasks=tasks)

    @classmethod
    def from_json_file(cls, path: str | Path) -> Scenario:
        """Load a scenario from a UTF-8 JSON file."""
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
