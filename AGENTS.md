# AGENTS.md

## Overview

`ibn` is a discrete-event resource pool scheduling simulator driven by LLM intent decisions. Pure stdlib — zero runtime dependencies. Managed with uv (Python 3.13 venv; code must stay `>=3.11` compatible, ruff target is `py311`).

## Commands

- Sync environment: `uv sync`
- All tests: `uv run pytest`
- Single file / single test: `uv run pytest tests/test_pool.py` / `uv run pytest tests/test_simulation.py::test_end_to_end`
- Lint: `uv run ruff check .`
- Format check (repo is formatted with ruff format): `uv run ruff format --check .`

Run lint + format check + tests before finishing any change. There is no CI; local runs are the only gate; Using basedpyright check the file after editing

## Architecture

Data flow per simulation run: `Scenario` (capacity + tasks; JSON-loadable via `Scenario.from_json_file`) → `Simulation.run()` pops `EventQueue` events in time order → at each task arrival `DecisionMaker.decide(task, pool_snapshot)` is called → returning an `Allocation` registers it on `TimelinePool`; anything else marks the task "undecided" (raw value recorded verbatim) → completion events trigger `QualityModel.evaluate`.

Module dependency direction: `events` / `resources` / `task` are leaves; `pool` depends on `resources`; `scheduler` depends on `pool` + `task`; `simulation` wires everything. New public names must be exported from `src/ibn/__init__.py`.

Key extension points (Protocols):

- `DecisionMaker` (`scheduler.py`) — THE LLM integration point; `LLMDecisionMaker` is an empty placeholder.
- `QualityModel` (`quality.py`) — `NaiveQualityModel` is a placeholder for future ground-truth metrics.

Tests stub the decision maker (see `FixedDecisionMaker` in `tests/test_simulation.py`); no network or LLM calls in tests.

## Deliberate design choices — do not "fix"

- `TimelinePool.register` is intentionally unconditional: overcommit is allowed and surfaces as utilization > 1.0. `would_exceed` is a passive query for future verifiers, not enforcement.
- `ResourceVector` dimensions are fixed (`memory_gb`, `cpu_cores`, `bandwidth_gbps`, `disk_gb`), not an arbitrary dict.
- Simulation default `until` is the last arrival; completions beyond `until` are still evaluated in a final sweep.
- `EventQueue` is deterministic: same-time events fire in scheduling order (insertion sequence breaks ties), and tests assert on this ordering.

## Conventions

- Google-style docstrings (Args / Returns / Raises); `from __future__ import annotations` in every module.
- Frozen dataclasses for value objects (`Task`, `Allocation`, `PoolSnapshot`, `ResourceVector`).
- Conventional commits in English (`feat:`, `fix:`, ...).
