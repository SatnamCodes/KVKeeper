# 0001: Scheduler interfaces (Role B, week 1)

Status: proposed. A and C, please confirm or correct the assumptions below.

## What B owns
- `kvkeeper/scheduler/`: `Scheduler`, `Request`, `SchedulerStats`, `MockBlockManager`, `MockRunner`.
- `kvkeeper/policy/base.py`: the `EvictionPolicy` protocol and the `Session` view that policies see.
- `StepOutput` in `kvkeeper/interfaces.py` (unchanged).

## Assumptions about A's `KVBlockManagerAPI` (please confirm)
1. `n` in `can_allocate(seq_id, n)` / `allocate(seq_id, n)` is a number of **tokens to add** to the sequence, not blocks. A fresh sequence passes its full prompt length.
2. `allocate` raises `MemoryError` when blocks run out; callers are expected to check `can_allocate` first.
3. `free(seq_id)` on an unknown sequence is a no-op.
4. `num_tokens(seq_id)` returns 0 for an unknown sequence.
5. `can_allocate` accounts for the extra block a copy-on-write append needs.

## Assumptions about C's events (please confirm)
- `ToolCallStarted` / `ToolCallFinished` are delivered to `Scheduler.on_tool_call_started` / `on_tool_call_finished`, keyed by `session_id`. A started event for a request that is not running is ignored.

## Assumption about A's model runner (please confirm)
- `ModelRunner.run(batch: Sequence[Request]) -> dict[request_id, sampled_token_id]`, one decode step per call.

## Policy contract
```python
class EvictionPolicy(Protocol):
    name: str
    def select_victims(self, paused: Sequence[Session], blocks_needed: int, now: float) -> list[Session]: ...
```
`paused` contains only sessions whose KV is still resident. A victim means "drop its KV and recompute on resume". Week 6 extends the return type to an action per session (keep / CPU / NVMe / drop).

## Memory-pressure order in the scheduler
1. Ask the policy which paused sessions to evict.
2. Evict any remaining paused sessions, oldest first.
3. Preempt running requests, newest first (recompute later).

Admission never preempts a running request; only decode-slot reservation does.

## Known simplifications (to be replaced)
- Whole-prompt prefill in the admitting step (chunked prefill and a per-step token budget: week 2).
- Head-of-line blocking in the waiting queue.
- A resumed tool call does not append the tool result's tokens to the prompt yet; the trace replayer (C) decides how that is represented.
