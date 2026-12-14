"""Tests for the trace format reader and writer (Role C)."""
import json                                     # build and check JSON lines by hand
from pathlib import Path                        # find the fixture file next to the tests

import pytest                                   # raises() checks the error messages

from kvkeeper.server.trace import (             # the code under test
    FIELDS,
    SCHEMA_VERSION,
    TraceTurn,
    dump_line,
    load_trace,
    parse_line,
    record_from_dict,
    write_trace,
)

# The sample file that every check below reads.
FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_trace.jsonl"

# One good line, used by the error tests. Tests change one key at a time.
GOOD = {
    "schema_version": SCHEMA_VERSION,           # current version
    "trace_id": "demo",                         # trace name
    "session_id": "s1",                         # one session
    "turn": 1,                                  # first turn
    "arrival_ms": 0.0,                          # starts at zero
    "prompt_tokens": 512,                       # prompt size
    "max_new_tokens": 64,                       # decode budget
    "tool_name": "search",                      # a tool call
    "tool_args": {"query": "kv"},               # its arguments
    "tool_latency_ms": 180.0,                   # its run time
}


def load_fixture():
    """Read the sample trace once per test that needs it."""
    return list(load_trace(FIXTURE))             # a list, so tests can index it


def test_sample_trace_has_all_turns():
    turns = load_fixture()                       # read the whole file
    assert len(turns) == 5                       # five lines in the sample
    assert [(t.session_id, t.turn) for t in turns] == [
        ("s1", 1), ("s1", 2), ("s1", 3), ("s2", 1), ("s2", 2),
    ]                                            # both sessions, in file order


def test_sample_trace_values_survive_the_read():
    first = load_fixture()[0]                    # the first turn of session s1
    assert first.trace_id == "demo"              # trace name is kept
    assert first.tool_name == "search"           # tool name is kept
    assert first.tool_args == {"query": "paged kv cache"}   # arguments are parsed
    assert first.tool_latency_ms == 180.0        # time stays a float
    assert first.prompt_tokens == 512            # count stays an int


def test_last_turn_of_a_session_has_no_tool():
    last = load_fixture()[2]                     # turn 3 of session s1
    assert last.tool_name == ""                  # empty string means no tool
    assert last.tool_args == {}                  # no arguments
    assert last.tool_latency_ms == 0.0           # no tool time


def test_dumped_line_has_keys_in_field_order():
    line = dump_line(load_fixture()[0])          # one line of JSON text
    assert list(json.loads(line)) == list(FIELDS)  # fixed order, no extra key
    assert json.loads(line)["schema_version"] == SCHEMA_VERSION  # version is written


def test_dump_and_parse_are_a_round_trip():
    turn = TraceTurn(                            # a record built in code
        trace_id="t", session_id="s", turn=2, arrival_ms=10.5,
        prompt_tokens=8, max_new_tokens=4, tool_name="grep",
        tool_args={"pattern": "x"}, tool_latency_ms=3.0,
    )
    assert parse_line(dump_line(turn)) == turn    # the text keeps every value


def test_write_then_load_gives_the_same_turns(tmp_path):
    turns = load_fixture()                       # start from the sample
    path = tmp_path / "out.jsonl"                # a fresh file in a temp folder
    assert write_trace(path, turns) == 5         # five lines were written
    assert list(load_trace(path)) == turns       # reading back gives equal records


def test_written_file_uses_lf_line_ends(tmp_path):
    path = tmp_path / "out.jsonl"                # the file to write
    write_trace(path, load_fixture()[:1])        # one line is enough
    assert path.read_bytes().endswith(b"\n")     # the line ends with LF
    assert b"\r\n" not in path.read_bytes()      # no Windows line ends inside


def test_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "sparse.jsonl"             # a file with empty lines
    path.write_text(dump_line(load_fixture()[0]) + "\n\n", encoding="utf-8")
    assert len(list(load_trace(path))) == 1       # one record, no error


def test_tool_args_default_is_own_dict():
    a = TraceTurn("t", "s", 1, 0.0, 4, 2)        # a turn with default arguments
    b = TraceTurn("t", "s", 2, 0.0, 4, 2)        # a second one
    a.tool_args["k"] = "v"                       # change only the first
    assert b.tool_args == {}                     # the second is untouched


def test_other_schema_version_is_rejected():
    raw = dict(GOOD, schema_version=99)          # a newer file
    with pytest.raises(ValueError, match="schema_version"):
        record_from_dict(raw)                    # the reader must refuse it


def test_missing_field_is_rejected():
    raw = dict(GOOD)                             # copy the good line
    del raw["tool_name"]                         # drop one field
    with pytest.raises(ValueError, match="missing"):
        record_from_dict(raw)                    # say which field is absent


def test_unknown_field_is_rejected():
    raw = dict(GOOD, tool_latency=180.0)         # a typo in the field name
    with pytest.raises(ValueError, match="unknown"):
        record_from_dict(raw)                    # a typo must fail loudly


def test_negative_latency_is_rejected():
    raw = dict(GOOD, tool_latency_ms=-1.0)       # time cannot go back
    with pytest.raises(ValueError, match="tool_latency_ms"):
        record_from_dict(raw)                    # refuse the line


def test_zero_prompt_tokens_is_rejected():
    raw = dict(GOOD, prompt_tokens=0)            # a prompt is never empty
    with pytest.raises(ValueError, match="prompt_tokens"):
        record_from_dict(raw)                    # refuse the line


def test_tool_args_must_be_an_object():
    raw = dict(GOOD, tool_args=["query"])        # a list is not an object
    with pytest.raises(ValueError, match="tool_args"):
        record_from_dict(raw)                    # refuse the line


def test_bad_json_names_the_file_and_line(tmp_path):
    path = tmp_path / "broken.jsonl"             # a file with one bad line
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"broken\.jsonl:1"):
        list(load_trace(path))                   # the message must say where
