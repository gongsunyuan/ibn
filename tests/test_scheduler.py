from ibn.pool import PoolSnapshot
from ibn.resources import ResourceVector
from ibn.scheduler import LLMDecisionMaker
from ibn.task import Task


def make_snapshot() -> PoolSnapshot:
    return PoolSnapshot(
        now=0.0,
        capacity=ResourceVector(10.0, 10, 10.0, 10.0),
        usage=ResourceVector(),
        utilization={"memory_gb": 0.0, "cpu_cores": 0.0, "bandwidth_gbps": 0.0, "disk_gb": 0.0},
        future_allocations=(),
    )


def test_llm_decision_maker_placeholder():
    """The LLM placeholder is wired in but currently returns None."""
    maker = LLMDecisionMaker()
    decision = maker.decide(Task("t1", 0.0, "train a model"), make_snapshot())
    assert decision is None
