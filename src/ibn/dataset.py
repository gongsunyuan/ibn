from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeGuard

_SUPPORTED_SCHEMA_VERSION = "1.1"
_ATOMIC_TYPES = (
    "exact",
    "threshold",
    "interval",
    "target",
    "ordinal",
    "categorical",
    "monotonic",
    "relative",
    "set",
)
_ATOMIC_TYPE_SET = frozenset(_ATOMIC_TYPES)
_EXPECTED_BEHAVIORS = frozenset({"scheduled", "clarify", "reject"})
_EXPECTATION_SOURCES = frozenset({"explicit", "implicit"})
_EXPECTATION_KINDS = frozenset({"hard", "soft"})
_EXPECTATION_REQUIRED_FIELDS = {
    "exact": ("value",),
    "threshold": ("op", "value"),
    "interval": ("lo", "hi"),
    "target": ("target", "tolerance"),
    "ordinal": ("required", "scale", "mapping"),
    "categorical": ("allowed",),
    "monotonic": ("direction", "normalize"),
    "relative": ("reference", "op"),
    "set": ("allowed",),
}


def load_json(path: str | Path) -> Any:
    """Load one UTF-8 JSON document.

    Args:
        path: Path to the JSON document.

    Returns:
        The decoded JSON value.

    Raises:
        OSError: If the file cannot be read.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: str | Path) -> list[Any]:
    """Load a UTF-8 JSON Lines document, ignoring blank lines.

    Args:
        path: Path to the JSON Lines document.

    Returns:
        One decoded JSON value per non-blank line, in file order.

    Raises:
        OSError: If the file cannot be read.
        json.JSONDecodeError: If any non-blank line is not valid JSON.
    """
    records: list[Any] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def load_dataset(data_dir: str | Path) -> dict[str, Any]:
    """Load the samples, registries, policies, and manifest for a dataset.

    ``samples.jsonl`` is the primary sample source. If ``samples.json`` is also
    present, both representations must decode to equal values. The manifest is
    read from ``draft.json``.

    Args:
        data_dir: Directory containing the dataset documents.

    Returns:
        A dictionary with exactly the keys ``samples``, ``metrics``,
        ``qoe_profiles``, ``system_policies``, and ``manifest``. Registry and
        policy values retain their source document structures.

    Raises:
        FileNotFoundError: If neither sample representation exists, or a required
            registry, policy, or manifest file is missing.
        OSError: If a dataset file cannot be read.
        json.JSONDecodeError: If a dataset file is not valid JSON.
        ValueError: If the JSON and JSONL sample representations differ.
    """
    root = Path(data_dir)
    json_path = root / "samples.json"
    jsonl_path = root / "samples.jsonl"
    has_json = json_path.exists()
    has_jsonl = jsonl_path.exists()

    if not has_json and not has_jsonl:
        raise FileNotFoundError(
            f"no samples found in {root}: expected samples.json or samples.jsonl"
        )

    json_samples = load_json(json_path) if has_json else None
    jsonl_samples = load_jsonl(jsonl_path) if has_jsonl else None
    if has_json and has_jsonl and json_samples != jsonl_samples:
        raise ValueError(f"samples.json and samples.jsonl do not match in {root}")

    return {
        "samples": jsonl_samples if has_jsonl else json_samples,
        "metrics": load_json(root / "metrics.json"),
        "qoe_profiles": load_json(root / "qoe_profiles.json"),
        "system_policies": load_json(root / "system_policies.json"),
        "manifest": load_json(root / "draft.json"),
    }


def validate_dataset(bundle: dict[str, Any]) -> list[str]:
    """Validate dataset structure and cross-document references.

    Content problems are accumulated rather than raised. Each error includes a
    path to the offending value where possible.

    Args:
        bundle: Dataset bundle in the format returned by :func:`load_dataset`.

    Returns:
        Deterministically ordered error messages; an empty list means valid.
    """
    if not isinstance(bundle, dict):
        return ["bundle must be an object"]

    errors: list[str] = []
    samples_value = bundle.get("samples")
    if isinstance(samples_value, list):
        samples = samples_value
    else:
        errors.append("bundle.samples must be a list")
        samples = []

    documents: dict[str, dict[str, Any]] = {}
    for key in ("metrics", "qoe_profiles", "system_policies", "manifest"):
        raw_document = bundle.get(key)
        document = _required_object(bundle, key, "bundle", errors)
        documents[key] = document
        if isinstance(raw_document, dict):
            _validate_schema_version(document, key, errors)

    metrics = _required_object(documents["metrics"], "metrics", "metrics", errors)
    measurement_models = _required_object(
        documents["metrics"], "measurement_models", "metrics", errors
    )
    profiles = _required_object(documents["qoe_profiles"], "profiles", "qoe_profiles", errors)
    policies = _required_object(documents["system_policies"], "policies", "system_policies", errors)

    manifest_value = bundle.get("manifest")
    if isinstance(manifest_value, dict):
        count = manifest_value.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            errors.append("manifest.count must be a non-negative integer")
        elif count != len(samples):
            errors.append(f"manifest.count is {count}, but found {len(samples)} samples")

    observed_types: set[str] = set()
    sample_ids: set[str] = set()
    groups: dict[str, list[tuple[str, Any]]] = {}

    for index, sample in enumerate(samples):
        path = f"samples[{index}]"
        if not isinstance(sample, dict):
            errors.append(f"{path} must be an object")
            continue

        _validate_schema_version(sample, path, errors)
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            errors.append(f"{path}.sample_id must be a non-empty string")
        elif sample_id in sample_ids:
            errors.append(f"{path}.sample_id duplicates {sample_id!r}")
        else:
            sample_ids.add(sample_id)

        group_id, workload = _validate_sample(
            sample,
            path,
            metrics,
            measurement_models,
            profiles,
            policies,
            observed_types,
            errors,
        )
        if group_id is not None:
            groups.setdefault(group_id, []).append((path, workload))

    for group_id, members in groups.items():
        first_path, first_workload = members[0]
        for path, workload in members[1:]:
            if workload != first_workload:
                errors.append(f"{path} workload differs from {first_path} in group {group_id!r}")

    missing_types = [name for name in _ATOMIC_TYPES if name not in observed_types]
    if missing_types:
        errors.append(
            "dataset is missing atomic expectation type coverage: " + ", ".join(missing_types)
        )

    return errors


def _validate_sample(
    sample: dict[str, Any],
    path: str,
    metrics: dict[str, Any],
    measurement_models: dict[str, Any],
    profiles: dict[str, Any],
    policies: dict[str, Any],
    observed_types: set[str],
    errors: list[str],
) -> tuple[str | None, Any]:
    design = _required_object(sample, "design", path, errors)
    simulate = _required_object(sample, "simulate", path, errors)
    validation = _required_object(sample, "validate", path, errors)

    intent_text = simulate.get("intent_text")
    if not isinstance(intent_text, str) or not intent_text:
        errors.append(f"{path}.simulate.intent_text must be a non-empty string")
        intent_text = ""
    arrival_time = simulate.get("arrival_time_s")
    if not _is_number(arrival_time):
        errors.append(f"{path}.simulate.arrival_time_s must be a number")

    _validate_expected_behavior(design, validation, path, errors)
    _validate_design_types(design, path, errors)

    reference = _required_object(validation, "reference", f"{path}.validate", errors)
    measurement_model = reference.get("measurement_model")
    if measurement_model is not None:
        _validate_named_reference(
            measurement_model,
            measurement_models,
            f"{path}.validate.reference.measurement_model",
            "measurement model",
            errors,
        )
    workload = reference.get("workload")
    if workload is not None and not isinstance(workload, dict):
        errors.append(f"{path}.validate.reference.workload must be an object or null")

    _validate_named_reference(
        validation.get("qoe_profile"),
        profiles,
        f"{path}.validate.qoe_profile",
        "QoE profile",
        errors,
    )
    _validate_named_reference(
        validation.get("system_policy"),
        policies,
        f"{path}.validate.system_policy",
        "system policy",
        errors,
    )

    if validation.get("scope") != "sample":
        errors.append(f"{path}.validate.scope must be 'sample'")
    aggregation = _required_object(validation, "aggregation", f"{path}.validate", errors)
    if aggregation.get("mode") != "weighted_sum":
        errors.append(f"{path}.validate.aggregation.mode must be 'weighted_sum'")
    if not isinstance(aggregation.get("hard_gate"), bool):
        errors.append(f"{path}.validate.aggregation.hard_gate must be a boolean")

    _validate_expectation_list(
        validation.get("expectations"),
        f"{path}.validate.expectations",
        intent_text,
        metrics,
        observed_types,
        errors,
    )
    _validate_alternatives(
        validation,
        path,
        intent_text,
        metrics,
        observed_types,
        errors,
    )

    group_id = design.get("group_id")
    if group_id is not None and (not isinstance(group_id, str) or not group_id):
        errors.append(f"{path}.design.group_id must be a non-empty string or null")
        group_id = None
    return group_id, workload


def _validate_expected_behavior(
    design: dict[str, Any],
    validation: dict[str, Any],
    path: str,
    errors: list[str],
) -> None:
    design_behavior = design.get("expected_behavior")
    if not isinstance(design_behavior, str) or design_behavior not in _EXPECTED_BEHAVIORS:
        errors.append(f"{path}.design.expected_behavior has invalid value {design_behavior!r}")

    rule = _required_object(validation, "expected_behavior", f"{path}.validate", errors)
    rule_path = f"{path}.validate.expected_behavior"
    allowed = rule.get("allowed")
    if not isinstance(allowed, list) or not allowed:
        errors.append(f"{rule_path}.allowed must be a non-empty list")
    else:
        for index, behavior in enumerate(allowed):
            if not isinstance(behavior, str) or behavior not in _EXPECTED_BEHAVIORS:
                errors.append(f"{rule_path}.allowed[{index}] has invalid value {behavior!r}")

    preferred = rule.get("preferred")
    if not isinstance(preferred, str) or preferred not in _EXPECTED_BEHAVIORS:
        errors.append(f"{rule_path}.preferred has invalid value {preferred!r}")
    else:
        if isinstance(allowed, list) and preferred not in allowed:
            errors.append(f"{rule_path}.preferred must be included in allowed")
        if isinstance(design_behavior, str) and design_behavior != preferred:
            errors.append(f"{path}.design.expected_behavior must match validate preferred behavior")


def _validate_design_types(design: dict[str, Any], path: str, errors: list[str]) -> None:
    primary_type = design.get("primary_type")
    primary_types = _ATOMIC_TYPE_SET | {"behavior", "alternatives"}
    if not isinstance(primary_type, str) or primary_type not in primary_types:
        errors.append(f"{path}.design.primary_type has invalid value {primary_type!r}")

    types = design.get("types")
    if not isinstance(types, list):
        errors.append(f"{path}.design.types must be a list")
        return
    for index, type_name in enumerate(types):
        if not isinstance(type_name, str) or type_name not in _ATOMIC_TYPE_SET:
            errors.append(f"{path}.design.types[{index}] has invalid value {type_name!r}")


def _validate_alternatives(
    validation: dict[str, Any],
    path: str,
    intent_text: str,
    metrics: dict[str, Any],
    observed_types: set[str],
    errors: list[str],
) -> None:
    if "alternatives" not in validation:
        return
    alternatives = validation["alternatives"]
    alternatives_path = f"{path}.validate.alternatives"
    if not isinstance(alternatives, dict):
        errors.append(f"{alternatives_path} must be an object")
        return
    if alternatives.get("mode") != "best_match":
        errors.append(f"{alternatives_path}.mode must be 'best_match'")

    sets = alternatives.get("sets")
    if not isinstance(sets, list) or not sets:
        errors.append(f"{alternatives_path}.sets must be a non-empty list")
        return
    for set_index, expectation_set in enumerate(sets):
        set_path = f"{alternatives_path}.sets[{set_index}]"
        if not isinstance(expectation_set, list) or not expectation_set:
            errors.append(f"{set_path} must be a non-empty list")
            continue
        _validate_expectation_list(
            expectation_set,
            set_path,
            intent_text,
            metrics,
            observed_types,
            errors,
        )


def _validate_expectation_list(
    expectations: Any,
    path: str,
    intent_text: str,
    metrics: dict[str, Any],
    observed_types: set[str],
    errors: list[str],
) -> None:
    if not isinstance(expectations, list):
        errors.append(f"{path} must be a list")
        return
    for index, expectation in enumerate(expectations):
        expectation_path = f"{path}[{index}]"
        if not isinstance(expectation, dict):
            errors.append(f"{expectation_path} must be an object")
            continue
        _validate_expectation(
            expectation,
            expectation_path,
            intent_text,
            metrics,
            observed_types,
            errors,
        )


def _validate_expectation(
    expectation: dict[str, Any],
    path: str,
    intent_text: str,
    metrics: dict[str, Any],
    observed_types: set[str],
    errors: list[str],
) -> None:
    expectation_id = expectation.get("id")
    if not isinstance(expectation_id, str) or not expectation_id:
        errors.append(f"{path}.id must be a non-empty string")

    type_name = expectation.get("type")
    if not isinstance(type_name, str) or type_name not in _ATOMIC_TYPE_SET:
        errors.append(f"{path}.type has unknown expectation type {type_name!r}")
    else:
        observed_types.add(type_name)
        for field in _EXPECTATION_REQUIRED_FIELDS[type_name]:
            if field not in expectation:
                errors.append(f"{path}.{field} is required for {type_name} expectations")

    metric = expectation.get("metric")
    _validate_named_reference(metric, metrics, f"{path}.metric", "metric", errors)

    kind = expectation.get("kind")
    if not isinstance(kind, str) or kind not in _EXPECTATION_KINDS:
        errors.append(f"{path}.kind has invalid value {kind!r}")
    source = expectation.get("source")
    if not isinstance(source, str) or source not in _EXPECTATION_SOURCES:
        errors.append(f"{path}.source has invalid value {source!r}")
    weight = expectation.get("weight")
    if not _is_number(weight) or weight < 0:
        errors.append(f"{path}.weight must be a non-negative number")

    if isinstance(source, str) and source in _EXPECTATION_SOURCES:
        evidence = expectation.get("evidence")
        if not isinstance(evidence, str) or not evidence:
            errors.append(f"{path}.evidence must be a non-empty string")
        elif evidence not in intent_text:
            errors.append(f"{path}.evidence is not a substring of simulate.intent_text")

    if isinstance(type_name, str) and "op" in expectation:
        operators = {"<", ">"} if type_name == "relative" else {"<", "<=", ">", ">="}
        op = expectation["op"]
        if type_name in {"threshold", "relative"} and (
            not isinstance(op, str) or op not in operators
        ):
            errors.append(f"{path}.op has invalid value {op!r} for {type_name}")
    if type_name == "monotonic" and "direction" in expectation:
        direction = expectation["direction"]
        if not isinstance(direction, str) or direction not in {"minimize", "maximize"}:
            errors.append(f"{path}.direction has invalid value {direction!r}")


def _validate_named_reference(
    value: Any,
    registry: dict[str, Any],
    path: str,
    label: str,
    errors: list[str],
) -> None:
    if not isinstance(value, str) or not value:
        errors.append(f"{path} must be a non-empty {label} reference")
    elif value not in registry:
        errors.append(f"{path} references unknown {label} {value!r}")


def _validate_schema_version(document: dict[str, Any], path: str, errors: list[str]) -> None:
    version = document.get("schema_version")
    if version != _SUPPORTED_SCHEMA_VERSION:
        errors.append(
            f"{path}.schema_version must be {_SUPPORTED_SCHEMA_VERSION!r}, got {version!r}"
        )


def _required_object(
    container: dict[str, Any], key: str, path: str, errors: list[str]
) -> dict[str, Any]:
    value = container.get(key)
    if not isinstance(value, dict):
        errors.append(f"{path}.{key} must be an object")
        return {}
    return value


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
