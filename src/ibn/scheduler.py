from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .pool import PoolSnapshot
from .task import Task


@dataclass(frozen=True)
class ClarifyDecision:
    """Request more information before making an allocation."""

    reason: str


@dataclass(frozen=True)
class RejectDecision:
    """Reject a request without making an allocation."""

    reason: str


class DecisionMaker(Protocol):
    """The decision point that will be implemented by an LLM.

    Given a task and a snapshot of the pool (current usage plus the future
    schedule), produce an allocation decision. The output format is
    intentionally unconstrained for now: returning an ``Allocation`` gets it
    registered by the simulation; anything else is recorded as an undecided
    task.
    """

    def decide(self, task: Task, snapshot: PoolSnapshot) -> Any: ...


class LLMDecisionMaker:
    """Placeholder for the real LLM implementation.

    How the LLM is called and what it returns will be defined later.
    """

    def decide(self, task: Task, snapshot: PoolSnapshot) -> Any:
        # TODO: LLM
        pass
