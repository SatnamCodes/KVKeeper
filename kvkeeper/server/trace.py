"""Trace format v1: one JSON line per agent turn (Role C).

A trace is one agent session saved to disk, so it can be replayed later.
The file is JSONL: one JSON object on one line, one line per turn.
C writes these lines from the live server. The trace replayer in ``bench/``
reads them back, so the scheduler and the predictor can work offline.

Why this format: an agent session is not one request. It is many turns.
Each turn ends in a tool call, and the session pauses while the tool runs.
The scheduler must know both the token counts and the tool delay.

The spec lives in ``docs/traces.md``. Change both in the same pull request.
"""
from __future__ import annotations                 # allow "str | None" on Python 3.11
import json                                        # every line is one JSON object
from dataclasses import asdict, dataclass, field   # small typed record, easy to dump
from pathlib import Path                           # paths work on Windows and Linux
from typing import Iterable, Iterator              # type hints for the helpers

# Bump this number when a field is removed or its meaning changes.
SCHEMA_VERSION = 1

# The key order of every line. Fixed order means small, readable git diffs.
FIELDS = (
    "schema_version",   # version of this format
    "trace_id",         # name of the whole trace, same on every line
    "session_id",       # one agent session; a trace may hold many
    "turn",             # turn number inside the session, starts at 1
    "arrival_ms",       # when the turn reached the server, ms from trace start
    "prompt_tokens",    # prompt tokens this turn must prefill
    "max_new_tokens",   # decode budget for this turn
    "tool_name",        # tool the turn called; "" means no tool call
    "tool_args",        # arguments of the tool call, as given by the agent
    "tool_latency_ms",  # how long the tool ran, ms; 0.0 when there is no tool
)


@dataclass
class TraceTurn:                     # one line of a trace file
    trace_id: str                    # name of the trace
    session_id: str                  # which session this turn belongs to
    turn: int                        # 1, 2, 3, ... per session
    arrival_ms: float                # arrival time, ms from the trace start
    prompt_tokens: int               # prompt size in tokens
    max_new_tokens: int              # decode budget in tokens
    tool_name: str = ""              # "" means the turn called no tool
    tool_args: dict = field(default_factory=dict)   # fresh dict per record
    tool_latency_ms: float = 0.0     # tool run time in ms; 0.0 with no tool


def dump_line(turn: TraceTurn) -> str:
    """Turn one record into one JSON line, keys always in FIELDS order."""
    raw = asdict(turn)                           # dataclass fields as a plain dict
    ordered = {"schema_version": SCHEMA_VERSION}  # put the version first
    for name in FIELDS:                          # copy the rest in FIELDS order
        if name in raw:                          # the version key is not a field
            ordered[name] = raw[name]            # keep the value as it is
    # No spaces after "," and ":": this keeps each line short.
    return json.dumps(ordered, separators=(",", ":"))


def _text(name: str, value: object) -> str:
    """Check that a value is a non-empty string and return it."""
    if not isinstance(value, str) or not value:            # must be a filled string
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value                                           # the caller uses the value


def _count(name: str, value: object, positive: bool = False) -> int:
    """Check that a value is a whole number, and return it as int."""
    if isinstance(value, bool) or not isinstance(value, int):   # True is not a count
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 0 or (positive and value == 0):              # range check
        limit = "positive" if positive else "not negative"
        raise ValueError(f"{name} must be {limit}, got {value}")
    return value                                            # the caller uses the value


def _ms(name: str, value: object) -> float:
    """Check that a value is a time in ms, and return it as float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):   # number only
        raise ValueError(f"{name} must be a number, got {value!r}")
    if value < 0:                                                       # time is forward
        raise ValueError(f"{name} must be not negative, got {value}")
    return float(value)                                # one type in every record


def _args(value: object) -> dict:
    """Check that tool_args is a JSON object with string keys."""
    if not isinstance(value, dict):                    # an object, not a list or string
        raise ValueError(f"tool_args must be an object, got {value!r}")
    for key in value:                                  # JSON keys are always strings
        if not isinstance(key, str):
            raise ValueError(f"tool_args keys must be strings, got {key!r}")
    return dict(value)                                 # copy, so callers cannot mutate


def record_from_dict(raw: dict) -> TraceTurn:
    """Build a TraceTurn from a parsed JSON object, or raise ValueError."""
    if not isinstance(raw, dict):                      # a line must be one object
        raise ValueError(f"a trace line must be a JSON object, got {type(raw).__name__}")
    missing = [name for name in FIELDS if name not in raw]      # required keys
    if missing:
        raise ValueError(f"trace line is missing {missing}")
    unknown = [name for name in raw if name not in FIELDS]      # likely a typo
    if unknown:
        raise ValueError(f"trace line has unknown fields {unknown}")
    if raw["schema_version"] != SCHEMA_VERSION:                 # other versions differ
        raise ValueError(
            f"unsupported schema_version {raw['schema_version']!r}, "
            f"this reader supports {SCHEMA_VERSION}"
        )
    return TraceTurn(                                  # check each value before building
        trace_id=_text("trace_id", raw["trace_id"]),
        session_id=_text("session_id", raw["session_id"]),
        turn=_count("turn", raw["turn"], positive=True),
        arrival_ms=_ms("arrival_ms", raw["arrival_ms"]),
        prompt_tokens=_count("prompt_tokens", raw["prompt_tokens"], positive=True),
        max_new_tokens=_count("max_new_tokens", raw["max_new_tokens"], positive=True),
        tool_name=_text("tool_name", raw["tool_name"]) if raw["tool_name"] else "",
        tool_args=_args(raw["tool_args"]),
        tool_latency_ms=_ms("tool_latency_ms", raw["tool_latency_ms"]),
    )


def parse_line(line: str) -> TraceTurn:
    """Parse one JSON line into a TraceTurn."""
    text = line.strip()                                # ignore spaces and the newline
    if not text:                                       # a blank line is a mistake
        raise ValueError("trace line is empty")
    try:
        raw = json.loads(text)                         # bad JSON fails here
    except json.JSONDecodeError as err:
        raise ValueError(f"trace line is not valid JSON: {err}") from err
    return record_from_dict(raw)                       # the checks live in one place


def load_trace(path: str | Path) -> Iterator[TraceTurn]:
    """Read a trace file and yield one TraceTurn per non-empty line."""
    with open(path, "r", encoding="utf-8") as handle:   # always read as UTF-8
        for number, line in enumerate(handle, start=1): # line number for errors
            if not line.strip():                        # skip blank lines
                continue
            try:
                yield parse_line(line)                  # parse and check one line
            except ValueError as err:                   # say which line is bad
                raise ValueError(f"{path}:{number}: {err}") from err


def write_trace(path: str | Path, turns: Iterable[TraceTurn]) -> int:
    """Write turns to a trace file, one JSON line each. Return the line count."""
    count = 0                                           # lines written so far
    with open(path, "w", encoding="utf-8", newline="\n") as handle:  # LF on Windows too
        for turn in turns:                              # one record per line
            handle.write(dump_line(turn))               # the JSON text
            handle.write("\n")                          # end the line
            count += 1                                  # count it
    return count                                        # callers can log this number
