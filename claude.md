# CLAUDE.md — KVKeeper

Guidance for Claude (and any AI assistant) working in this repo. Read this first.

## What this project is

KVKeeper is an LLM inference server, built from scratch, that treats an agent's
tool-call pause as a scheduling event. While a session waits on a tool, KVKeeper
decides whether to **keep, offload (CPU/NVMe), compress (FP8), or drop-and-recompute**
its KV cache, then **prefetches it back before the tool returns**.

Novel contributions (keep these in mind when reviewing anything):
- **C1** Pause-duration predictor — LightGBM quantile regression (distribution, not a point)
- **C2** Cost-based tiering policy — minimise expected resume latency + memory pressure
- **C3** Just-in-time prefetch — start reload at predicted P80 resume, on a separate CUDA stream
- **C4** Fork-aware radix prefix cache — copy-on-write branches, eviction costed across children
- **C5** Online feedback loop — log mispredictions to Postgres, retrain nightly

Full spec: `docs/project_description.md`. Team split: `docs/team_plan.md`.

## How to work with this team (important)

1. **We write the code ourselves.** Do not write or rewrite code unless explicitly asked.
   Default mode is: explain, review, point out bugs, suggest approaches, answer questions.
2. **When asked for code**, comment every line in simple words and add a short
   explanation before each block. The goal is that the team learns while building.
3. **Prefer hints over answers** when someone is stuck — say where the bug is and why,
   and let them fix it, unless they ask for the fix.
4. **Never invent numbers.** Every reported result must be measured, with a committed
   config, git SHA, and reproduction command in `bench/README.md`.
5. **Keep MPI-SWS / ClawVM work separate.** No code or data from that research in this repo;
   cite it where the reload-cost idea is discussed.

## Team and ownership

| Owner | Area | Main dirs |
|---|---|---|
| A — Satnam | Engine & kernels: model runner, paged KV, Triton kernels, memory tiers, reload-cost benchmarks | `kvkeeper/engine/`, `kvkeeper/kernels/`, `kvkeeper/tiers/`, `bench/micro/` |
| B — Teammate 2 | Scheduling & ML: batching, chunked prefill, preemption, predictor, policy, prefetch timing, spec decoding | `kvkeeper/scheduler/`, `kvkeeper/predictor/`, `kvkeeper/policy/` |
| C — Teammate 3 | Serving, infra, eval: API, session events, trace replayer, Docker, Prometheus/Grafana, baselines, demo | `kvkeeper/server/`, `infra/`, `bench/replay/`, `notebooks/` |

When reviewing a change, flag anything that crosses into another owner's area.

## Interfaces (the contracts between owners)

Changing any of these needs agreement from both sides. Until the real one lands, mock it.

```python
# A -> B
class KVBlockManager:
    def allocate(self, session_id, n_tokens): ...
    def free(self, session_id): ...
    def move(self, session_id, tier): ...           # tier: HBM | CPU | NVME | FP8_CPU | DROPPED
    def prefetch(self, session_id, deadline_s): ...  # async, returns handle
    def stats(self): ...                             # bytes per tier, free blocks, hit rate

# B -> C
Scheduler.step() -> StepOutput(sequences_run, tokens_out)

# C -> B
tool_call_started(session_id, tool_name, args)
tool_call_finished(session_id, latency_s)
```

Shared Prometheus metric names and Postgres table schemas live in `kvkeeper/common/`.
Do not hardcode metric names elsewhere.

## Planned repo layout

```
kvkeeper/
  common/      # shared types, metric names, config
  engine/      # model runner, paged KV block manager, sampler
  kernels/     # Triton kernels (+ CUDA C++ fallbacks) and PyTorch references
  tiers/       # pinned CPU pool, NVMe spill, async prefetch streams
  scheduler/   # continuous batching, chunked prefill, preemption
  predictor/   # features, LightGBM quantile model, LLM baseline, retraining
  policy/      # cost-based tiering (C2), JIT prefetch timing (C3), radix cache (C4)
  server/      # FastAPI OpenAI-compatible API, SSE, session registry
bench/
  micro/       # reload-cost + kernel microbenchmarks
  replay/      # agent trace replayer
  README.md    # every published number + reproduction command
tests/         # unit, kernel-correctness, mocked-GPU tests
infra/         # Dockerfile, docker-compose, Grafana dashboards, (Helm stretch)
notebooks/     # analysis
docs/
```

## Stack

Python 3.11 (asyncio), PyTorch, Triton, CUDA C++ (1–2 kernels), FastAPI, LightGBM,
Postgres + pgvector, Prometheus, Grafana, Nsight Systems, Docker, GitHub Actions, PyTest.

## Hardware and models

- Dev GPU: RTX 4060 Laptop, **8 GB** — tight memory is on purpose (real eviction pressure).
  Assume 8 GB in every memory estimate. Optional cloud A100/H100 run at the end.
- Models: Llama-3.2-1B (trace replay), Qwen3-1.7B (live agent), one 3–4B model (pressure test).

## Conventions

- Branch per person, PRs reviewed by one teammate, **signed commits**, merge to `main` ≥ 2×/week.
- Every kernel has a PyTorch reference and a correctness test (`torch.testing.assert_close`
  with stated tolerances), plus a roofline number (achieved GB/s vs. peak).
- Engine output must match HF `generate` (greedy) before any optimisation is merged.
- Wrap hot paths in NVTX ranges so Nsight traces stay readable.
- CI perf gate: a PR fails if p95 TTFT regresses by more than 5%.
- Type hints on public functions; no global mutable state outside the registry/managers.

## Commands (fill in as they exist)

```bash
pip install -e ".[dev]"          # install
pytest tests/                    # all tests
pytest tests/kernels -k paged    # one kernel's correctness tests
python -m kvkeeper.server        # run the API server
python bench/replay/run.py --config bench/configs/<name>.yaml   # trace replay
docker compose -f infra/docker-compose.yml up                   # full stack
```

## 10-week milestones

| Week | A: Engine/kernels | B: Scheduling/ML | C: Serving/infra/eval |
|---|---|---|---|
| 1 | Model runner + paged KV, matches HF | Scheduler skeleton on mock KV | Repo, CI, API skeleton, trace format |
| 2 | PyTorch paged attention, decode path | Continuous batching + chunked prefill | Streaming API + trace replayer |
| 3 | Triton paged-attention kernel | Preemption, LRU baseline | Prometheus/Grafana, Docker Compose |
| 4 | FP8 KV kernels | Speculative decoding | Agent traces with tool latencies |
| 5 | CPU/NVMe tiers + reload-cost benchmarks | Pause predictor v1 | Postgres feature store, vLLM baseline |
| 6 | Async prefetch, C++ transfer path | Tiering policy on A's cost model | SGLang + LMCache baselines |
| 7 | Fused RMSNorm+RoPE, FP4 ablation | JIT prefetch + branch sharing | **First end-to-end result vs LRU** |
| 8 | Nsight profiling, kernel tuning | Retraining loop | Dashboards, live Qwen3 demo |
| 9 | Prefill/decode split (with C) | Ablations | KV-aware router (with A), CI perf gate |
| 10 | Policy as vLLM plugin; upstream PR | Predictor write-up | Final benchmarks, blog, demo video |

**Current week:** 1 — update this line every Monday.

## Evaluation (don't drift from this)

Baselines: LRU, LFU, recompute-always, offload-always, vLLM prefix caching, SGLang
RadixAttention, vLLM + LMCache, oracle (true pause times).
Headline metrics: **resume stall ms**, TTFT p50/p95/p99, concurrent agents at SLO,
$/1M tokens, J/token, pause MAE + P80 coverage, policy regret vs. oracle.
Ablations: −C1, −C2, −C3, −C4, −FP8.

## Open decisions

- [ ] GitHub Actions vs GitLab CI
- [ ] Block size for paged KV (16 vs 32 tokens)
- [ ] Trace source for SWE-bench Lite runs with recorded tool latencies
- [ ] Where CI runs GPU tests (self-hosted runner on a teammate's machine?)