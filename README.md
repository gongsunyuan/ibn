# ibn — LLM Intent-Driven Resource Pool Scheduling Simulator

`ibn` is a Python research codebase for **safe LLM-assisted intent orchestration in
multi-tenant networks**. It explores how natural-language tenant intents can be
translated into resource-allocation decisions, and how those decisions can be
evaluated offline before they are trusted.

It contains two related but independent cores:

1. **Discrete-event scheduling simulator** — a `TimelinePool` of shared resources
   (CPU, memory, disk, bandwidth) receives task arrivals over a virtual clock.
   A pluggable `DecisionMaker` (rule-based stub or LLM-backed) decides whether each
   task is *scheduled* (with an explicit allocation), *clarified*, or *rejected*.
2. **Deterministic offline evaluator** — scores decisions against a 14-sample
   synthetic Chinese intent dataset (`P01`–`P14`), with workload measurement,
   feasibility checks, nine atomic expectation types, and resource-efficiency
   scoring.

`runner` is a narrow, explicit adapter that connects the two cores for one dataset
sample at a time, without making either core depend on the other.

## Features

- **Pluggable decision boundary**: `LLMDecisionMaker` accepts any injected client
  with a `complete(prompt)` method; `LangChainClient` adapts LangChain chat models
  (e.g. `ChatOpenAI`, DeepSeek) via `.env` configuration. LLM prompts only see
  public task fields and pool state — never hidden workloads or expectations.
- **Strict decision parsing**: LLM JSON output is validated by handwritten stdlib
  code (`data/schema/llm_decision.schema.json` documents the contract); malformed
  output becomes an `invalid` evaluation case instead of being silently repaired.
- **Hard-gate evaluation**: behavior, workload feasibility, and hard expectations
  are gates — a failed gate zeroes the overall score. Soft expectations receive
  weighted partial credit; resource efficiency is scored only after all gates pass.
- **Deterministic and testable**: the event queue fires in time order with
  insertion-sequence tie-breaking; all 268 tests run offline with fake clients and
  never touch the network.

## Requirements

- Python >= 3.11 (developed on 3.13 via `.python-version`)
- [uv](https://docs.astral.sh/uv/) for environment management

## Quick start

```bash
uv sync                 # create the environment
uv run pytest           # run all tests (268 passing)
uv run ruff check .     # lint
uvx basedpyright src    # type-check
```

### Using a real LLM (optional)

Create a `.env` file (git-ignored) in the project root:

```dotenv
OPENAI_API_KEY=sk-...
OPENAI_MODEL=deepseek-chat        # or any compatible model
OPENAI_BASE_URL=https://api.deepseek.com   # optional, for compatible endpoints
```

Then build a client and plug it into the scheduler:

```python
from ibn import LLMDecisionMaker
from ibn.langchain_client import LangChainClient

client = LangChainClient.from_env()       # reads .env
decider = LLMDecisionMaker(client)
```

Keep credentials in environment variables or `.env` — never in source or data.

## Repository layout

```
project/
├── src/ibn/            # runtime package (public API re-exported from __init__.py)
│   ├── simulation.py   # discrete-event core (EventQueue + VirtualClock)
│   ├── scheduler.py    # DecisionMaker protocol + LLMDecisionMaker
│   ├── pool.py         # TimelinePool: timeline-aware resource accounting
│   ├── evaluation.py   # offline scorer (feasibility / expectations / efficiency)
│   ├── runner.py       # explicit adapter: dataset sample → simulation → scoring
│   └── langchain_client.py
├── data/               # 14-sample intent dataset, registries, policies, schemas
│   └── README.md       # dataset rationale, sample matrix, scoring layers
├── tests/              # deterministic unit/integration tests (no network calls)
├── sample-schema.py    # standalone stub — NOT the dataset schema
└── AGENTS.md           # architecture contracts and invariants (read before editing)
```

## Status and limitations

- A DeepSeek smoke run covered samples P01/P10/P11 (P10/P11 passed; P01 failed
  bandwidth and disk feasibility). No full-dataset real-model evaluation yet.
- `NaiveQualityModel` only echoes allocation basics; it is not the offline scorer.
- Resource-efficiency scoring (`resource_efficient_v1`) is offline-only; scheduler
  integration and automatic minimum-feasible-baseline solving are unfinished.
- No shared-pool batch simulation or CLI benchmark runner; runners are Python APIs.
- Workloads and weights are synthetic, unreviewed, and uncalibrated.

## Contributing

See `AGENTS.md` for architecture invariants, dataset contracts, and coding
conventions. Run lint, format check, basedpyright, and tests before finishing any
change. Commit messages follow Conventional Commits (`feat:`, `fix:`, ...).

## License

Research code — no license specified yet.
