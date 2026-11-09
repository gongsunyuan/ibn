from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ibn.dataset import load_dataset, load_json, load_jsonl, validate_dataset

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ATOMIC_TYPES = {
    "exact",
    "threshold",
    "interval",
    "target",
    "ordinal",
    "categorical",
    "monotonic",
    "relative",
    "set",
}


def _sample(bundle: dict[str, Any], sample_id: str) -> dict[str, Any]:
    return next(sample for sample in bundle["samples"] if sample["sample_id"] == sample_id)


def _expectation(
    sample: dict[str, Any], index: int = 0, alternative_index: int | None = None
) -> dict[str, Any]:
    if alternative_index is None:
        return sample["validate"]["expectations"][index]
    return sample["validate"]["alternatives"]["sets"][alternative_index][index]


def _assert_error(bundle: dict[str, Any], fragment: str) -> list[str]:
    errors = validate_dataset(bundle)
    assert any(fragment in error for error in errors), errors
    return errors


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def test_load_dataset_reads_repository_documents():
    bundle = load_dataset(DATA_DIR)

    assert set(bundle) == {
        "samples",
        "metrics",
        "qoe_profiles",
        "system_policies",
        "manifest",
    }
    assert len(bundle["samples"]) == 14
    assert bundle["samples"] == load_json(DATA_DIR / "samples.json")
    assert bundle["samples"] == load_jsonl(DATA_DIR / "samples.jsonl")
    assert bundle["manifest"]["count"] == 14
    assert bundle["metrics"]["registry_id"] == "realistic_zh_metrics_v2"
    assert set(bundle["qoe_profiles"]["profiles"]) == {"zh_default_v1"}
    assert set(bundle["system_policies"]["policies"]) == {"resource_efficient_v1"}


def test_repository_dataset_passes_validation():
    assert validate_dataset(load_dataset(DATA_DIR)) == []


def test_sample_schema_declares_current_atomic_contract():
    schema = load_json(DATA_DIR / "schema" / "sample.schema.json")

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert set(schema["$defs"]["atomic_type"]["enum"]) == ATOMIC_TYPES
    assert len(schema["$defs"]["expectation"]["allOf"]) == 9
    assert schema["properties"]["validate"]["$ref"] == "#/$defs/validate"


def test_load_dataset_rejects_divergent_sample_representations(tmp_path):
    data_dir = tmp_path / "data"
    shutil.copytree(DATA_DIR, data_dir)
    readable_samples = load_json(data_dir / "samples.json")
    readable_samples[0]["sample_id"] = "changed"
    _write_json(data_dir / "samples.json", readable_samples)

    with pytest.raises(ValueError, match="samples.json and samples.jsonl do not match"):
        load_dataset(data_dir)


def test_load_jsonl_propagates_json_parse_errors(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text('{"sample_id": "P01"}\nnot-json\n', encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_jsonl(path)


def test_load_dataset_requires_a_sample_representation(tmp_path):
    with pytest.raises(FileNotFoundError, match="expected samples.json or samples.jsonl"):
        load_dataset(tmp_path)


def test_manifest_count_must_match_sample_count():
    bundle = load_dataset(DATA_DIR)
    bundle["manifest"]["count"] = 13

    _assert_error(bundle, "manifest.count is 13, but found 14 samples")


def test_sample_ids_must_be_unique():
    bundle = load_dataset(DATA_DIR)
    bundle["samples"][1]["sample_id"] = bundle["samples"][0]["sample_id"]

    _assert_error(bundle, "sample_id duplicates 'P01'")


@pytest.mark.parametrize(
    "document", ["samples", "metrics", "qoe_profiles", "system_policies", "manifest"]
)
def test_schema_version_is_checked(document):
    bundle = load_dataset(DATA_DIR)
    target = bundle["samples"][0] if document == "samples" else bundle[document]
    target["schema_version"] = "2.0"

    _assert_error(bundle, "schema_version must be '1.1', got '2.0'")


def test_expected_behavior_values_must_be_known_and_consistent():
    bundle = load_dataset(DATA_DIR)
    sample = _sample(bundle, "P10")
    sample["design"]["expected_behavior"] = "execute"
    sample["validate"]["expected_behavior"] = {
        "allowed": ["execute"],
        "preferred": "execute",
    }

    errors = validate_dataset(bundle)

    assert sum("expected_behavior" in error and "invalid value" in error for error in errors) == 3


@pytest.mark.parametrize(("sample_id", "alternative_index"), [("P01", None), ("P13", 0)])
def test_expectation_types_are_validated_in_samples_and_alternatives(sample_id, alternative_index):
    bundle = load_dataset(DATA_DIR)
    expectation = _expectation(_sample(bundle, sample_id), alternative_index=alternative_index)
    expectation["type"] = "unknown"

    _assert_error(bundle, "unknown expectation type 'unknown'")


@pytest.mark.parametrize(("sample_id", "alternative_index"), [("P01", None), ("P13", 0)])
def test_metric_references_are_validated_in_samples_and_alternatives(sample_id, alternative_index):
    bundle = load_dataset(DATA_DIR)
    expectation = _expectation(_sample(bundle, sample_id), alternative_index=alternative_index)
    expectation["metric"] = "missing_metric"

    _assert_error(bundle, "references unknown metric 'missing_metric'")


@pytest.mark.parametrize(
    ("field", "label"),
    [("qoe_profile", "QoE profile"), ("system_policy", "system policy")],
)
def test_sample_profile_and_policy_references_must_exist(field, label):
    bundle = load_dataset(DATA_DIR)
    _sample(bundle, "P01")["validate"][field] = "missing"

    _assert_error(bundle, f"references unknown {label} 'missing'")


def test_measurement_model_references_must_exist():
    bundle = load_dataset(DATA_DIR)
    _sample(bundle, "P01")["validate"]["reference"]["measurement_model"] = "missing"

    _assert_error(bundle, "references unknown measurement model 'missing'")


@pytest.mark.parametrize(
    ("sample_id", "alternative_index"),
    [("P01", None), ("P05", None), ("P13", 0), ("P13", 1)],
)
def test_expectation_evidence_must_be_an_intent_substring(sample_id, alternative_index):
    bundle = load_dataset(DATA_DIR)
    expectation = _expectation(_sample(bundle, sample_id), alternative_index=alternative_index)
    expectation["evidence"] = "not present in the intent"

    _assert_error(bundle, "evidence is not a substring of simulate.intent_text")


@pytest.mark.parametrize(("sample_id", "group_id"), [("P07", "G1"), ("P09", "G2"), ("P13", "G3")])
def test_shared_group_workloads_must_match(sample_id, group_id):
    bundle = load_dataset(DATA_DIR)
    workload = _sample(bundle, sample_id)["validate"]["reference"]["workload"]
    workload["cpu_core_seconds"] += 1

    _assert_error(bundle, f"in group '{group_id}'")


def test_atomic_type_coverage_is_a_dataset_level_requirement():
    bundle = load_dataset(DATA_DIR)
    expectations = _sample(bundle, "P01")["validate"]["expectations"]
    expectations.pop(0)

    _assert_error(bundle, "missing atomic expectation type coverage: exact")


def test_malformed_content_is_reported_without_raising():
    bundle = load_dataset(DATA_DIR)
    bundle["samples"][1] = None
    _sample(bundle, "P01")["validate"]["expectations"] = None

    errors = validate_dataset(bundle)

    assert "samples[1] must be an object" in errors
    assert "samples[0].validate.expectations must be a list" in errors


@pytest.mark.parametrize(("sample_id", "alternative_index"), [("P01", None), ("P13", 0)])
def test_zero_expectation_weight_is_allowed(sample_id, alternative_index):
    bundle = load_dataset(DATA_DIR)
    expectation = _expectation(_sample(bundle, sample_id), alternative_index=alternative_index)
    expectation["weight"] = 0

    assert validate_dataset(bundle) == []
