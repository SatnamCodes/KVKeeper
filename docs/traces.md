# Trace format v1 (Role C)

Status: proposed. B, please read the last section and confirm.

A trace is one saved agent session that we can replay offline.
The file is JSONL: one JSON object on one line, one line per turn.
The reader and the writer live in `kvkeeper/server/trace.py`.
The version number is in the same module: `SCHEMA_VERSION = 1`.

## Why one line per turn

An agent session is not one request. It is many turns.
Each turn ends in a tool call. The server pauses the session while the tool runs.
The scheduler must know two things: the tokens of each turn, and the delay of each tool.
So one line holds one turn, not one whole session.

## Fields

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | int | Format version. This version is `1`. |
| `trace_id` | string | Name of the whole trace. Same value on every line. |
| `session_id` | string | One agent session. A trace file may hold many sessions. |
| `turn` | int | Turn number inside the session. Starts at `1`. |
| `arrival_ms` | number | When the turn reached the server, ms from the trace start. |
| `prompt_tokens` | int | Prompt tokens this turn must prefill. Must be positive. |
| `max_new_tokens` | int | Decode budget for this turn. Must be positive. |
| `tool_name` | string | Tool the turn called. `""` means "no tool call". |
| `tool_args` | object | Tool arguments as the agent sent them. `{}` if no tool. |
| `tool_latency_ms` | number | How long the tool ran, in ms. `0.0` if no tool. |

## Rules

1. One JSON object per line. No trailing comma. No comments inside the file.
2. Key order is fixed, as in the table above. This keeps git diffs small.
3. All times are milliseconds from the start of the trace, as numbers.
4. `turn` starts at `1` and goes up by one per turn of the same session.
5. `prompt_tokens` and `max_new_tokens` are always positive.
6. Unknown fields are an error. A typo must fail loudly, not pass silently.
7. A different `schema_version` is an error. The reader supports version `1` only.
8. The file is UTF-8 with LF line ends, also on Windows.

## Example

```json
{"schema_version":1,"trace_id":"demo","session_id":"s1","turn":1,"arrival_ms":0.0,"prompt_tokens":512,"max_new_tokens":64,"tool_name":"search","tool_args":{"query":"kv cache"},"tool_latency_ms":180.0}
{"schema_version":1,"trace_id":"demo","session_id":"s1","turn":2,"arrival_ms":420.0,"prompt_tokens":640,"max_new_tokens":64,"tool_name":"","tool_args":{},"tool_latency_ms":0.0}
```

The first line is a turn that calls the tool `search`. The tool runs for 180 ms.
The second line is the next turn. It has no tool call, so it ends the session.

A whole sample file is at `tests/fixtures/sample_trace.jsonl`.

## How to use it

```python
from kvkeeper.server.trace import load_trace, write_trace

for turn in load_trace("tests/fixtures/sample_trace.jsonl"):
    print(turn.session_id, turn.turn, turn.tool_name)
```

`load_trace` reads a file and yields one record per line.
On a bad line it raises `ValueError` with the file name and the line number.
`write_trace` writes records and returns the number of lines written.
`dump_line` and `parse_line` work on one line, so tests need no file.

## What version 1 does not hold

These are on purpose. Add them in a later version, with a new number:
- the tool result text, and the tokens it adds to the next prompt;
- TTFT and decode time per turn (live server only, measured at run time);
- the model name and the sampling settings.

## Note for B

This format does not change any interface in `kvkeeper/interfaces.py`.
It only gives the replayer a fixed input.
The predictor will read these lines to learn pause lengths: a turn with a tool
call gives the features, and the next `arrival_ms` minus the tool start gives
the label. Please confirm that this is the data your week-5 predictor needs.
