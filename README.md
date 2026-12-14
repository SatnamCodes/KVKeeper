# KVKeeper

KVKeeper is an LLM inference server built from scratch. It treats an agent's
tool-call pause as a scheduling event: while a session waits on a tool, KVKeeper
decides whether to keep, offload, compress or drop the session's KV cache, and
prefetches it back before the tool returns.

Status: week 1. The scheduler runs on a mock KV cache and a mock model. There is
no HTTP API yet.

## Setup

You need Python 3.11. Start from the team repo:
```bash
git clone git@github.com:SatnamCodes/KVKeeper.git
cd KVKeeper
```

On Windows (Git Bash):
```bash
py -3.11 -m venv .venv           # make a private Python for this repo
source .venv/Scripts/activate    # activate it
pip install -e ".[dev]"          # install the package and the dev tools
```

On Linux or macOS:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Commands

These work everywhere:
```bash
pytest tests -q      # run the tests
ruff check .         # check style and obvious bugs
```

On Linux, macOS and CI, a `Makefile` gives short names: `make install`,
`make test`, `make lint`, `make clean`. Run `make` to list the targets. `make` is
not installed on Windows by default, so use the plain commands there.

## Layout

| Path | What lives there | Owner |
|---|---|---|
| `kvkeeper/engine/`, `kvkeeper/kernels/`, `kvkeeper/tiers/` | model runner, paged KV, Triton kernels, memory tiers | A (Satnam) |
| `kvkeeper/scheduler/`, `kvkeeper/predictor/`, `kvkeeper/policy/` | batching, preemption, pause predictor, tiering policy | B |
| `kvkeeper/server/`, `bench/`, `deploy/`, `notebooks/` | API, session events, trace replayer, Docker, dashboards | C |

## Docs

- `claude.md` — the spec, the team split and the 10-week milestones.
- `docs/decisions/` — interface decisions between owners. `0001` covers the
  scheduler interfaces.

## Rules

Write your own code. Open a branch per person, get one teammate to review, sign
your commits, and merge to `main` at least twice a week. Never publish a number
you did not measure.
