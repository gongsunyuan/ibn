import json

from ibn.resources import ResourceVector
from ibn.task import Scenario, Task


def test_task_profile_defaults_to_none():
    """The hidden-metrics placeholder defaults to None."""
    task = Task("t1", 0.0, "train a model")
    assert task.profile is None


def test_scenario_from_json_file(tmp_path):
    """A scenario loads from a JSON file, profile passed through verbatim."""
    data = {
        "capacity": {
            "memory_gb": 100.0,
            "cpu_cores": 64,
            "bandwidth_gbps": 100.0,
            "disk_gb": 1000.0,
        },
        "tasks": [
            {"task_id": "t1", "arrival_time": 0.0, "intent_text": "训练一个模型"},
            {
                "task_id": "t2",
                "arrival_time": 60.0,
                "intent_text": "migrate the data",
                "profile": {"deadline": 300},
            },
        ],
    }
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    scenario = Scenario.from_json_file(path)

    assert scenario.capacity == ResourceVector(100.0, 64, 100.0, 1000.0)
    assert scenario.tasks[0].profile is None
    assert scenario.tasks[1].profile == {"deadline": 300}
