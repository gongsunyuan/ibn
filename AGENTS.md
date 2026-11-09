# AGENTS.md

## Overview

`ibn` 0.2.0 contains two related parts:

1. A discrete-event resource-pool scheduling simulator driven by pluggable intent decisions.
2. A deterministic offline evaluator for a 14-sample synthetic Chinese intent dataset, including workload measurement, feasibility checks, expectation scoring, and resource-efficiency scoring.

The simulator and evaluator remain independent cores. `run_dataset_sample` provides an explicit, single-sample adapter that runs one dataset sample through both without turning either core into a dependency of the other. `run_dataset_samples` repeats this adapter in dataset order with a fresh pool per sample.

The core simulator, evaluator, and decision parser use only the Python standard library. `langchain_client` adds `langchain-core`, `langchain-openai`, and `python-dotenv` runtime dependencies for chat-model access and local environment-file loading. The project uses a `src/` layout and is managed with uv. `.python-version` selects Python 3.13, but code must remain `>=3.11` compatible; Ruff targets `py311`.

## Commands

- Sync the environment: `uv sync`
- Run all tests: `uv run pytest`
- Run one test file: `uv run pytest tests/test_pool.py`
- Run one test: `uv run pytest tests/test_simulation.py::test_end_to_end`
- Lint: `uv run ruff check .`
- Check formatting: `uv run ruff format --check .`
- Type-check source and tests: `uvx basedpyright src tests`
- Type-check an edited Python file: `uvx basedpyright path/to/file.py`

Run lint, format check, basedpyright, and tests before finishing any change. basedpyright is configured in `pyproject.toml` but is not currently a locked dev dependency, so use `uvx` unless that dependency changes. There is no CI; local runs are the only gate.

## Repository map

- `src/ibn/`: runtime package and public Python API.
- `data/`: dataset, registries, policies, manifest, JSON Schemas, and dataset documentation.
- `tests/`: deterministic unit/integration tests; `tests/fixtures/evaluation_cases.json` contains offline decision traces.
- `data/README.md`: detailed dataset rationale, sample matrix, scoring layers, and annotation rules.
- `sample-schema.py`: standalone stub; it is not the dataset schema or part of the runtime package. The schema documents live under `data/schema/`.

## Architecture

### Simulation path

A simulation run flows as follows:

`Scenario` (capacity plus tasks, loadable through `Scenario.from_json_file`) → `Simulation.run()` schedules arrivals on `EventQueue` → each arrival calls `DecisionMaker.decide(task, pool_snapshot)` → an `Allocation` result is registered unconditionally on `TimelinePool`; any other result is recorded verbatim as `undecided` → allocation completion events invoke `QualityModel.evaluate`. Undecided tasks are also evaluated immediately with `allocation=None`.

`SimulationResult` retains outcomes, quality reports, and the final pool, and exposes summary and peak-utilization helpers. The `Simulation` core does not call the offline evaluator; the explicit runner below orchestrates both.

### Offline dataset/evaluation path

The offline path uses plain dictionaries rather than the simulation dataclasses:

`load_dataset(data_dir)` → optional `validate_dataset(bundle)` → `evaluate_dataset_case(bundle, case)` → resolve the sample, measurement model, QoE profile, and system policy → `evaluate_case(...)`.

For a `scheduled` case, evaluation calls `compute_actual_metrics`, `score_feasibility`, and `score_expectation`, selects any `best_match` alternative, computes efficiency when eligible, and aggregates the report. `evaluate_dataset_directory` is the convenience loader for multiple cases. Case structure is documented in `data/schema/evaluation_case.schema.json`, with examples in `tests/fixtures/evaluation_cases.json`.

`load_dataset` checks file loading and JSON/JSONL sample equality, but does **not** run content validation; call `validate_dataset` separately. Validation returns an ordered list of errors instead of raising for malformed content.

### Connected dataset runners

`run_dataset_sample` converts the selected sample into a fresh one-task `Scenario`, runs `Simulation`, translates the raw decision into an evaluation case, and calls `evaluate_dataset_case`. It returns a `SampleRunResult` containing the original `SimulationResult`, the converted case, and the evaluation report. Public runner names are re-exported from `ibn`.

Each call uses a fresh pool and exposes only the sample ID, arrival time, and intent text through `Task`; hidden workloads, expectations, and other validation data are not given to the decider. An `Allocation` becomes a `scheduled` case through explicit time/resource conversion. `ClarifyDecision` and `RejectDecision` become `clarify` and `reject` cases with `allocation=None`. Every other decision becomes `invalid`; the runner does not infer behavior from free-form values. Optional baselines are forwarded without automatic derivation.

`run_dataset_samples` runs every sample in dataset order through the same single-sample adapter, with a fresh pool for each sample and optional baselines keyed by sample ID. It returns a `DatasetRunResult` with detailed runs and a JSON-serializable summary. It neither derives decisions nor shares allocation state between samples.

These are Python APIs, not a CLI. The offline scorer remains independently usable and is not an end-to-end simulation by itself.

### LLM decision boundary

`LLMDecisionMaker` accepts an injected `LLMClient` with a text `complete(prompt)` method. Its prompt contains only public task fields and pool state, never hidden workloads or expectations. The client returns JSON matching `data/schema/llm_decision.schema.json`: `scheduled` with start/end/resources, `clarify` with a reason, or `reject` with a reason. The runtime parser is handwritten stdlib Python and does not execute the JSON Schema.

`parse_llm_decision` checks exact fields, finite numbers, non-negative resources, integer CPU cores, task arrival/start ordering, and non-empty reasons. The system supplies the trusted task ID. Malformed client output becomes `InvalidDecision`, which the runner evaluates as `invalid`; client transport errors are not hidden. Tests use fake clients and never make network calls.

`LangChainClient` adapts a LangChain `BaseChatModel` through `invoke()`. `LangChainClient.from_env()` builds `ChatOpenAI` using `OPENAI_MODEL`, optional `OPENAI_BASE_URL`, and LangChain's standard `OPENAI_API_KEY` handling. By default it finds the nearest `.env` in the current working directory or its parents without overriding existing process environment variables; pass `env_file=None` to disable file loading or provide a path for a different file. The factory sets a 30-second default timeout and disables automatic retries. A DeepSeek smoke run covered P01/P10/P11; P10/P11 passed, while P01 failed bandwidth and disk feasibility. No full-dataset real-model evaluation has been run. Keep credentials in environment variables or the ignored `.env` file, never in source or committed data.

### Module boundaries

Dependency direction within `src/ibn/`:

- `events`, `resources`, `dataset`, `expectations`, and `measurement` have no internal package dependencies.
- `langchain_client` depends on LangChain packages and has no internal package dependencies.
- `task` and `pool` depend on `resources`.
- `quality` depends on `pool` + `task`; `scheduler` depends on `pool` + `resources` + `task`.
- `simulation` wires `events`, `pool`, `quality`, `scheduler`, and `task`.
- `evaluation` depends on `dataset`, `expectations`, and `measurement`.
- `runner` depends on `evaluation`, `pool`, `resources`, `scheduler`, `simulation`, and `task`.
- `__init__.py` re-exports the public API.

Keep the simulation and evaluation cores independent; use explicit adapters such as `runner` for conversions. Export new public names from `src/ibn/__init__.py` and keep `__all__` sorted.

## Dataset contracts

- Schema version is currently `1.1`; the manifest and tests currently expect 14 samples (`P01`–`P14`).
- `samples.jsonl` is the primary sample store. If `samples.json` is also present, both must decode to exactly equal values. Update both together; `sample.json` is a readable copy of P01 and must follow P01 changes.
- `load_dataset` also requires `metrics.json`, `qoe_profiles.json`, `system_policies.json`, and the `draft.json` manifest. Keep the manifest count/matrix and `data/README.md` synchronized with intentional sample changes.
- The nine atomic expectation types are `exact`, `threshold`, `interval`, `target`, `ordinal`, `categorical`, `monotonic`, `relative`, and `set`. Dataset-wide coverage of all nine is enforced.
- `validate_dataset` checks schema versions, unique sample IDs, named registry references, behavior consistency, required expectation fields, evidence substrings, shared-group workload equality, and atomic-type coverage. Group members must retain identical hidden workloads.
- Runtime validation is handwritten stdlib Python; it does not execute the JSON Schemas. When changing a data contract, update the Python validator/scorers, `data/schema/*.schema.json`, fixtures, and tests together.
- Keep `intent_text` natural and free of label leakage: no internal atomic-type names, metric IDs, profile/model names, hidden levels, or scoring terminology. User-invisible interpretations belong in `validate` as documented implicit/soft assumptions.
- Every expectation needs non-empty `evidence` found verbatim in `simulate.intent_text`. Do not add unexplained resource caps or efficiency language to user intents. Default resource efficiency belongs in `system_policies.json`, not per-sample expectations.
- The workloads and weights are synthetic, unreviewed, and uncalibrated. Resource amount is only a cost proxy, not a monetary cost model.

## Evaluation invariants

- Supported expected behaviors are `scheduled`, `clarify`, and `reject`; evaluation cases may additionally represent `invalid` output. Correct non-scheduled behavior requires `allocation=None` and returns early without feasibility, intent, or efficiency measurement. A non-scheduled decision carrying an allocation is invalid.
- A scheduled decision requires an allocation and, for workload-bearing samples, a measurement model. `allocation.task_id` must match the sample ID. Missing required allocation fields and other invalid allocations produce diagnostics and fail the report rather than being silently repaired.
- `batch_resource_v1` derives execution time from the maximum of CPU and transfer time, with CPU parallelism capped by the workload. `completion_time_s` is wait time plus modeled execution time; it is **not** `allocation.end`, which only ends the reservation window.
- Behavior, workload feasibility, and hard expectations form hard gates. A failed gate makes `overall_score` zero. Hard expectations do not participate in the soft weighted average; with only hard expectations, intent score is 1 when all pass and 0 otherwise.
- Soft expectations receive weighted partial credit. Zero-weight expectations are valid and excluded from weighted averages. `best_match` alternatives choose the highest-scoring eligible set, with the earliest set winning ties; shared expectations still apply.
- Atomic scores are clamped to `[0, 1]`. Missing or invalid runtime metrics/baselines normally produce `score=None`, `passed=None`, and an `unscored` diagnostic rather than an implicit zero. Invalid expectation definitions raise `TypeError`/`ValueError`. Do not erase this distinction during aggregation.
- Resource efficiency is scored only after all hard gates pass. It requires the case-supplied `minimum_feasible_allocation` baseline; a missing baseline yields `efficiency_score=None` plus diagnostics, not zero. Overall aggregation renormalizes over available scored components.
- Treat `SCORER_VERSION`, report keys, score semantics, and diagnostics as compatibility surfaces. Update tests and fixtures deliberately when changing them.

## Deliberate design choices — do not "fix"

- `TimelinePool.register` is intentionally unconditional: overcommit is allowed and surfaces as utilization above 1.0. `would_exceed` is a passive query for future verifiers, not enforcement.
- Allocation windows are half-open (`[start, end)`); touching windows do not overlap.
- `ResourceVector` dimensions are fixed (`memory_gb`, `cpu_cores`, `bandwidth_gbps`, `disk_gb`), not an arbitrary dictionary. Subtraction may produce negative values.
- Simulation's default `until` is the last arrival. Completions beyond `until` are still evaluated in a final sweep, without advancing the clock to those completion times.
- `EventQueue` is deterministic: events fire in time order, and insertion sequence breaks same-time ties. Tests assert this ordering.
- The simulation and offline evaluator have different time and allocation representations; do not silently unify them without an explicit conversion contract. `runner` is the narrow adapter for single dataset samples, not a general unification of the two models.

## Testing and coding conventions

- Tests must remain deterministic and must not make network or LLM calls. Stub scheduling decisions (see `FixedDecisionMaker` in `tests/test_simulation.py`) and use plain-dictionary traces for offline evaluation.
- Use `tests/test_runner.py` as the reference for connected-path tests: stub decisions, verify the converted case, and compare against direct `evaluate_dataset_case` results. Use `tests/test_llm.py` fake clients for structured LLM output tests and `tests/test_langchain_client.py` fake chat models for LangChain tests.
- Use in-memory copies or `tmp_path` when testing malformed/mutated datasets; never modify repository data as a test side effect.
- Use Google-style docstrings (`Args` / `Returns` / `Raises`) and `from __future__ import annotations` in every new module.
- Use frozen dataclasses for immutable value objects such as `Task`, `Allocation`, `PoolSnapshot`, and `ResourceVector`; result/report containers need not be frozen.
- Ruff enforces a 100-character line length. Match the existing typed, stdlib-only style.
- Use conventional commit messages in English (`feat:`, `fix:`, ...).

## Current limitations

- `LLMDecisionMaker` implements structured JSON conversion through an injected `LLMClient`. `LangChainClient` provides `ChatOpenAI` access; only the three-sample DeepSeek smoke run above has been verified.
- `QualityModel` is a protocol; `NaiveQualityModel` only echoes allocation basics and is not the offline dataset scorer.
- `resource_efficient_v1` is implemented for offline scoring only. Scheduler integration and automatic minimum-feasible-baseline solving are unfinished; evaluation fixtures supply baselines explicitly.
- `run_dataset_sample` handles one sample in a fresh one-task pool. `run_dataset_samples` repeats this independently for every dataset sample; there is no shared-pool batch simulation or CLI benchmark runner.
- No real ground-truth workload model or pricing model is currently implemented.
