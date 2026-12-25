"""Synthetic offline tests for tools/menunav_audit.py (DSH-003).

Every record below is generated in the test; no real log, service, camera,
desktop input or network resource is used.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "menunav_audit.py"

REQUIRED = (
    "run",
    "connection",
    "id",
    "action",
    "result",
    "epoch",
    "depth",
    "index",
    "executions",
    "ms",
)


def record(
    rid: int,
    action: str,
    result: str,
    *,
    epoch: int = 7,
    depth: int = 0,
    index: int = 0,
    executions: int = 0,
    ms: int | float | None = None,
    run: str = "run-a",
    connection: int = 1,
) -> dict:
    return {
        "run": run,
        "connection": connection,
        "id": rid,
        "action": action,
        "result": result,
        "epoch": epoch,
        "depth": depth,
        "index": index,
        "executions": executions,
        "ms": rid * 10 if ms is None else ms,
    }


def round_records(
    *,
    start_id: int = 1,
    root: int = 0,
    new: int = 1,
    epoch: int = 7,
    run: str = "run-a",
    connection: int = 1,
) -> list[dict]:
    """One canonical complete round: ready -> entered -> back -> selected -> ready."""
    return [
        record(start_id, "STATUS", "ready", epoch=epoch, depth=0, index=root, run=run, connection=connection),
        record(start_id + 1, "RIGHT", "entered", epoch=epoch, depth=1, index=0, run=run, connection=connection),
        record(start_id + 2, "LEFT", "back", epoch=epoch, depth=0, index=root, run=run, connection=connection),
        record(start_id + 3, "NEXT", "selected", epoch=epoch, depth=0, index=new, run=run, connection=connection),
        record(start_id + 4, "STATUS", "ready", epoch=epoch, depth=0, index=new, run=run, connection=connection),
    ]


def encode_records(records: list[dict]) -> bytes:
    return b"".join(
        (json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for item in records
    )


def invoke(path: Path) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(TOOL), str(path)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert proc.stderr == b""
    text = proc.stdout.decode("utf-8")
    assert text.endswith("\n") and text.count("\n") == 1
    return proc.returncode, json.loads(text)


def run_bytes(tmp_path: Path, data: bytes, name: str = "sample.jsonl") -> tuple[int, dict, str]:
    path = tmp_path / name
    path.write_bytes(data)
    code, summary = invoke(path)
    assert summary["exit_code"] == code
    return code, summary, json.dumps(summary, ensure_ascii=False)


def run_records(tmp_path: Path, records: list[dict], name: str = "sample.jsonl") -> tuple[int, dict, str]:
    return run_bytes(tmp_path, encode_records(records), name=name)


# ---------------------------------------------------------------------------
# Complete rounds, multiple rounds and grouping
# ---------------------------------------------------------------------------


def test_single_complete_round_exit_zero_and_summary(tmp_path):
    code, summary, _ = run_records(tmp_path, round_records())
    assert code == 0
    assert summary["tool"] == "menunav_audit"
    assert summary["status"] == "passed"
    assert summary["completed"] == 1
    assert summary["completed_by_epoch"] == [
        {"run": "run-a", "connection": 1, "epoch": 7, "completed": 1}
    ]
    assert summary["total_lines"] == 5
    assert summary["valid_records"] == 5
    assert summary["failures"] == []
    assert summary["failure_lines"] == []


def test_multiple_rounds_same_epoch_and_wraparound(tmp_path):
    recs = (
        round_records(start_id=1, root=0, new=1)
        + round_records(start_id=6, root=1, new=2)
        + round_records(start_id=11, root=2, new=0)
    )
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 0
    assert summary["completed"] == 3
    assert summary["completed_by_epoch"] == [
        {"run": "run-a", "connection": 1, "epoch": 7, "completed": 3}
    ]
    assert summary["valid_records"] == 15
    assert summary["failures"] == []


def test_epochs_are_isolated_but_share_group_id_and_time_checks(tmp_path):
    steps = {
        1: [("STATUS", "ready", 0, 0), ("RIGHT", "entered", 1, 0), ("LEFT", "back", 0, 0),
            ("NEXT", "selected", 0, 1), ("STATUS", "ready", 0, 1)],
        2: [("STATUS", "ready", 0, 2), ("RIGHT", "entered", 1, 0), ("LEFT", "back", 0, 2),
            ("NEXT", "selected", 0, 3), ("STATUS", "ready", 0, 3)],
    }
    recs = []
    rid = 0
    for step in range(5):
        for epoch in (1, 2):
            rid += 1
            action, result, depth, index = steps[epoch][step]
            recs.append(record(rid, action, result, epoch=epoch, depth=depth, index=index, ms=rid * 10))
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 0
    assert summary["completed"] == 2
    assert summary["completed_by_epoch"] == [
        {"run": "run-a", "connection": 1, "epoch": 1, "completed": 1},
        {"run": "run-a", "connection": 1, "epoch": 2, "completed": 1},
    ]
    assert summary["failures"] == []


def test_steps_spread_over_different_epochs_do_not_combine(tmp_path):
    actions = [
        ("STATUS", "ready", 0, 0),
        ("RIGHT", "entered", 1, 0),
        ("LEFT", "back", 0, 0),
        ("NEXT", "selected", 0, 1),
        ("STATUS", "ready", 0, 1),
    ]
    recs = [
        record(i + 1, action, result, epoch=100 + i, depth=depth, index=index)
        for i, (action, result, depth, index) in enumerate(actions)
    ]
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 1
    assert summary["completed"] == 0
    assert summary["failures"] == []


def test_run_and_connection_groups_are_independent(tmp_path):
    recs = (
        round_records(start_id=1, run="run-a", connection=1, epoch=7)
        + round_records(start_id=1, run="run-a", connection=2, epoch=7)
        + round_records(start_id=1, run="run-b", connection=1, epoch=7)
    )
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 0
    assert summary["completed"] == 3
    assert summary["completed_by_epoch"] == [
        {"run": "run-a", "connection": 1, "epoch": 7, "completed": 1},
        {"run": "run-a", "connection": 2, "epoch": 7, "completed": 1},
        {"run": "run-b", "connection": 1, "epoch": 7, "completed": 1},
    ]
    assert summary["failures"] == []


def test_duplicate_id_only_affects_its_group(tmp_path):
    recs = round_records(start_id=1, run="run-a", connection=1)
    # A second group starts again at id 1 and has no problem.
    recs += round_records(start_id=1, run="run-b", connection=1)
    recs.append(record(5, "STATUS", "busy", run="run-a", connection=1, ms=60, index=9))
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["completed"] == 2
    assert summary["failure_lines"] == [11]
    assert summary["failures"][0]["code"] == "id_out_of_order"


# ---------------------------------------------------------------------------
# Incomplete/failed attempts: exit 1, no anomaly
# ---------------------------------------------------------------------------


def test_empty_file_is_incomplete_not_anomaly(tmp_path):
    code, summary, _ = run_bytes(tmp_path, b"")
    assert code == 1
    assert summary["status"] == "incomplete"
    assert summary["completed"] == 0
    assert summary["total_lines"] == 0
    assert summary["failures"] == []


def test_missing_final_status_is_incomplete(tmp_path):
    code, summary, _ = run_records(tmp_path, round_records()[:4])
    assert code == 1
    assert summary["completed"] == 0
    assert summary["valid_records"] == 4
    assert summary["failures"] == []


def test_status_busy_and_ready_may_be_inserted_between_steps(tmp_path):
    recs = [
        record(1, "STATUS", "busy", epoch=3, depth=0, index=9),
        record(2, "STATUS", "ready", epoch=3, depth=0, index=4),
        record(3, "STATUS", "busy", epoch=3, depth=0, index=4),
        record(4, "STATUS", "ready", epoch=3, depth=0, index=4),
        record(5, "RIGHT", "entered", epoch=3, depth=1, index=0),
        record(6, "STATUS", "ready", epoch=3, depth=1, index=0),
        record(7, "STATUS", "busy", epoch=3, depth=2, index=99),
        record(8, "LEFT", "back", epoch=3, depth=0, index=4),
        record(9, "STATUS", "ready", epoch=3, depth=0, index=4),
        record(10, "STATUS", "busy", epoch=3, depth=1, index=0),
        record(11, "NEXT", "selected", epoch=3, depth=0, index=2),
        record(12, "STATUS", "busy", epoch=3, depth=0, index=99),
        record(13, "STATUS", "ready", epoch=3, depth=0, index=2),
    ]
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 0
    assert summary["completed"] == 1
    assert summary["valid_records"] == 13
    assert summary["failures"] == []


@pytest.mark.parametrize("breaker", ["stale", "blocked", "closed", "disconnected", "error"])
def test_break_results_cannot_be_stitched_into_success(tmp_path, breaker):
    recs = [
        record(1, "STATUS", "ready", depth=0, index=0),
        record(2, "RIGHT", "entered", depth=1, index=0),
        record(3, "STATUS", breaker, depth=0, index=0),
        record(4, "LEFT", "back", depth=0, index=0),
        record(5, "NEXT", "selected", depth=0, index=1),
        record(6, "STATUS", "ready", depth=0, index=1),
    ]
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 1
    assert summary["completed"] == 0
    # blocked/stale/error are ordinary outcomes, not malformed records.
    assert summary["failures"] == []
    assert summary["failure_lines"] == []


@pytest.mark.parametrize("failure_result", ["blocked", "stale"])
def test_right_failure_results_are_normal_but_reset_progress(tmp_path, failure_result):
    recs = round_records()
    recs[1]["result"] = failure_result
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 1
    assert summary["completed"] == 0
    assert summary["failures"] == []


def test_after_stale_a_fresh_full_round_is_required_and_accepted(tmp_path):
    recs = [
        record(1, "STATUS", "ready", depth=0, index=0),
        record(2, "RIGHT", "entered", depth=1, index=0),
        record(3, "STATUS", "stale", depth=0, index=0),
    ]
    recs += round_records(start_id=4, root=0, new=1)
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 0
    assert summary["completed"] == 1
    assert summary["failures"] == []


@pytest.mark.parametrize("terminal", ["closed", "disconnected"])
def test_closed_or_disconnected_epoch_is_terminal_but_new_epoch_is_isolated(tmp_path, terminal):
    recs = [
        record(1, "STATUS", "ready", epoch=5, depth=0, index=0),
        record(2, "RIGHT", "entered", epoch=5, depth=1, index=0),
        record(3, "STATUS", terminal, epoch=5, depth=0, index=0),
    ]
    # Same epoch must not revive after terminal close/disconnect.
    recs += round_records(start_id=4, root=0, new=1, epoch=5)
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 1
    assert summary["completed"] == 0
    assert summary["failures"] == []

    recs2 = recs + round_records(start_id=9, root=0, new=1, epoch=6)
    code, summary, _ = run_records(tmp_path, recs2, name="second.jsonl")
    assert code == 0
    assert summary["completed"] == 1
    assert summary["completed_by_epoch"] == [
        {"run": "run-a", "connection": 1, "epoch": 6, "completed": 1}
    ]


GEOMETRY_CASES = [
    ("initial_ready_not_root", 0, {"depth": 1}),
    ("right_depth_zero", 1, {"depth": 0}),
    ("right_depth_two", 1, {"depth": 2}),
    ("left_wrong_root_index", 2, {"index": 1}),
    ("left_wrong_depth", 2, {"depth": 1}),
    ("next_same_old_index", 3, {"index": 0}),
    ("next_wrong_depth", 3, {"depth": 1}),
    ("next_wrong_result", 3, {"result": "blocked"}),
    ("final_wrong_index", 4, {"index": 2}),
    ("final_wrong_depth", 4, {"depth": 1}),
    ("final_busy_only", 4, {"result": "busy"}),
]


@pytest.mark.parametrize("name,position,updates", GEOMETRY_CASES, ids=[c[0] for c in GEOMETRY_CASES])
def test_bad_geometry_or_result_never_counts_as_complete(tmp_path, name, position, updates):
    recs = round_records(root=0, new=1)
    recs[position].update(updates)
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 1, name
    assert summary["completed"] == 0
    assert summary["failures"] == []


# ---------------------------------------------------------------------------
# Forbidden actions, executions, ids, time and structural anomalies: exit 2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("action", ["CANCEL", "CONFIRM", "UP", "DOWN", "status", "MOVE", ""])
def test_actions_outside_whitelist_are_forbidden(tmp_path, action):
    recs = [record(1, action, "closed")]
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["completed"] == 0
    assert summary["valid_records"] == 0
    assert summary["failures"] == [{"line": 1, "code": "forbidden_action"}]
    assert summary["failure_lines"] == [1]


def test_forbidden_action_after_completion_keeps_count_but_exit_two(tmp_path):
    recs = round_records() + [record(6, "CANCEL", "closed", ms=60)]
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["completed"] == 1
    assert summary["valid_records"] == 5
    assert summary["failure_lines"] == [6]
    assert summary["failures"][0]["code"] == "forbidden_action"


@pytest.mark.parametrize("bad_value", [1, -1, True, 0.0])
def test_executions_must_be_integer_zero(tmp_path, bad_value):
    recs = round_records()
    recs[2]["executions"] = bad_value
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["completed"] == 0
    assert summary["failure_lines"] == [3]
    assert summary["failures"][0]["line"] == 3
    assert summary["failures"][0]["code"] in {"executions_nonzero", "invalid_type"}


def test_nonzero_executions_label_and_interrupt_sequence(tmp_path):
    recs = round_records()
    recs[2]["executions"] = 2
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["failures"] == [{"line": 3, "code": "executions_nonzero"}]
    assert summary["completed"] == 0


def test_duplicate_id_is_anomaly_and_breaks_sequence(tmp_path):
    # 1,2,2,3,4: only the duplicate line is anomalous; ordering then resyncs.
    recs = [record(rid, "STATUS", "ready", index=0) for rid in (1, 2, 2, 3, 4)]
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["completed"] == 0
    assert summary["failure_lines"] == [3]
    assert summary["failures"][0] == {
        "line": 3, "code": "id_out_of_order", "expected": 3, "got": 2
    }


def test_gap_and_backwards_ids_are_each_flagged(tmp_path):
    recs = [record(rid, "STATUS", "ready", index=0) for rid in (1, 2, 4, 5)]
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["failure_lines"] == [3]
    assert summary["failures"][0]["expected"] == 3 and summary["failures"][0]["got"] == 4

    recs2 = [record(rid, "STATUS", "ready", index=0) for rid in (1, 3, 2)]
    code, summary, _ = run_records(tmp_path, recs2, name="back.jsonl")
    assert code == 2
    assert summary["failure_lines"] == [2, 3]


def test_id_must_start_at_one(tmp_path):
    recs = [record(2, "STATUS", "ready", index=0)]
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["failures"][0]["code"] == "id_out_of_order"
    assert summary["failures"][0]["expected"] == 1


def test_duplicate_after_completed_round_does_not_erase_completion(tmp_path):
    recs = round_records() + [record(5, "STATUS", "ready", ms=60, index=1)]
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["completed"] == 1
    assert summary["failure_lines"] == [6]
    assert summary["failures"][0]["code"] == "id_out_of_order"


def test_time_regression_is_anomaly_and_resets_progress(tmp_path):
    recs = round_records()
    recs[2]["ms"] = 9  # previous record was id2 -> 20ms
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["completed"] == 0
    assert summary["failure_lines"] == [3]
    assert summary["failures"] == [{"line": 3, "code": "time_regression"}]
    # line 3 itself is not counted as a valid record; lines 4-5 remain valid.
    assert summary["valid_records"] == 4


def test_equal_monotonic_timestamps_are_allowed(tmp_path):
    recs = round_records()
    for item in recs:
        item["ms"] = 100
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 0
    assert summary["completed"] == 1
    assert summary["failures"] == []


def test_time_regression_does_not_interrupt_a_completed_earlier_round(tmp_path):
    recs = round_records()
    recs.append(record(6, "STATUS", "busy", ms=99))  # previous id5 was 50ms -> 99 ok
    recs.append(record(7, "STATUS", "busy", ms=98))  # regression on line 7
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["completed"] == 1
    assert summary["failure_lines"] == [7]


def test_anomaly_interrupts_partial_sequence_without_auto_completion(tmp_path):
    recs = [
        record(1, "STATUS", "ready", depth=0, index=0),
        record(2, "RIGHT", "entered", depth=1, index=0),
        record(3, "STATUS", "busy", executions=1, depth=0, index=0),
        record(4, "LEFT", "back", depth=0, index=0),
        record(5, "NEXT", "selected", depth=0, index=1),
        record(6, "STATUS", "ready", depth=0, index=1),
    ]
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["completed"] == 0
    assert summary["failure_lines"] == [3]
    assert summary["failures"][0]["code"] == "executions_nonzero"


def test_fresh_round_after_anomaly_can_complete_but_exit_stays_two(tmp_path):
    bad = [record(1, "STATUS", "ready"), record(2, "RIGHT", "entered", depth=1),
           record(3, "STATUS", "busy", executions=1)]
    code, summary, _ = run_records(tmp_path, bad + round_records(start_id=4), name="fresh.jsonl")
    assert code == 2
    assert summary["completed"] == 1
    assert summary["failure_lines"] == [3]
    assert summary["valid_records"] == 7


@pytest.mark.parametrize(
    "raw,expected_code",
    [
        (b"not-json SECRET_MARKER\n", "invalid_json"),
        (b"\xff\xfeSECRET_MARKER\n", "invalid_utf8"),
        (b"\n", "invalid_json"),
        (b"   \r\n", "invalid_json"),
        (b"[1,2,3]\n", "not_object"),
        (b'"just a string SECRET_MARKER"\n', "not_object"),
        (b"null\n", "not_object"),
        (b'{"run":"x","connection":1,"id":1,"action":"STATUS","result":"ready",'
         b'"epoch":0,"depth":0,"index":0,"executions":0,"ms":NaN}\n', "invalid_json"),
    ],
)
def test_bad_lines_are_anomalies_and_never_echoed(tmp_path, raw, expected_code):
    code, summary, emitted = run_bytes(tmp_path, raw)
    assert code == 2
    assert summary["completed"] == 0
    assert summary["failure_lines"] == [1]
    assert summary["failures"][0]["code"] == expected_code
    assert "SECRET_MARKER" not in emitted
    assert "not-json" not in emitted
    assert "just a string" not in emitted


def test_corrupt_line_resets_all_inflight_groups(tmp_path):
    data = encode_records(
        [record(1, "STATUS", "ready", ms=10), record(2, "RIGHT", "entered", depth=1, ms=20)]
    )
    data += b"BROKEN_SECRET_MARKER\n"
    data += encode_records(
        [
            record(3, "LEFT", "back", depth=0, index=0, ms=30),
            record(4, "NEXT", "selected", depth=0, index=1, ms=40),
            record(5, "STATUS", "ready", depth=0, index=1, ms=50),
        ]
    )
    code, summary, emitted = run_bytes(tmp_path, data)
    assert code == 2
    assert summary["failure_lines"] == [3]
    assert summary["failures"] == [{"line": 3, "code": "invalid_json"}]
    assert "SECRET_MARKER" not in emitted
    assert summary["completed"] == 0
    assert summary["valid_records"] == 5


# ---------------------------------------------------------------------------
# Field presence / type validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing", REQUIRED, ids=list(REQUIRED))
def test_each_missing_field_is_reported_by_name(tmp_path, missing):
    recs = round_records()
    extra = record(6, "STATUS", "busy", ms=60)
    del extra[missing]
    recs.append(extra)
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["completed"] == 1
    assert summary["failure_lines"] == [6]
    assert summary["failures"] == [{"line": 6, "code": "missing_field", "field": missing}]


@pytest.mark.parametrize(
    "field,bad_value,expected_code",
    [
        ("run", 123, "invalid_type"),
        ("connection", True, "invalid_type"),
        ("connection", "1", "invalid_type"),
        ("id", 6.0, "invalid_type"),
        ("id", True, "invalid_type"),
        ("id", 0, "invalid_value"),
        ("action", 1, "invalid_type"),
        ("result", None, "invalid_type"),
        ("epoch", "7", "invalid_type"),
        ("epoch", -1, "invalid_value"),
        ("depth", False, "invalid_type"),
        ("depth", -1, "invalid_value"),
        ("index", 1.0, "invalid_type"),
        ("index", -1, "invalid_value"),
        ("executions", 0.0, "invalid_type"),
        ("executions", "0", "invalid_type"),
        ("ms", "60", "invalid_type"),
        ("ms", False, "invalid_type"),
        ("ms", -1, "invalid_value"),
    ],
)
def test_invalid_field_types_and_values(tmp_path, field, bad_value, expected_code):
    recs = round_records()
    extra = record(6, "STATUS", "busy", ms=60)
    extra[field] = bad_value
    recs.append(extra)
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 2
    assert summary["completed"] == 1
    assert summary["failure_lines"] == [6]
    assert summary["failures"] == [
        {"line": 6, "code": expected_code, "field": field}
    ]


def test_required_fields_all_absent_reports_first_missing_only(tmp_path):
    code, summary, _ = run_bytes(tmp_path, b"{}\n")
    assert code == 2
    assert summary["failure_lines"] == [1]
    assert summary["failures"][0]["code"] == "missing_field"
    assert summary["failures"][0]["field"] == "run"


def test_extra_fields_are_ignored_and_not_echoed(tmp_path):
    recs = round_records()
    for item in recs:
        item["note"] = "SECRET_NOTE_VALUE"
        item["auth_token"] = "SECRET_TOKEN_VALUE"
        item["nested"] = {"anything": [1, 2, 3]}
        item["ms_label"] = "ignored"
    code, summary, emitted = run_records(tmp_path, recs)
    assert code == 0
    assert summary["completed"] == 1
    assert summary["failures"] == []
    assert "SECRET_NOTE_VALUE" not in emitted
    assert "SECRET_TOKEN_VALUE" not in emitted


def test_utf8_bom_on_first_line_and_unicode_run_are_supported(tmp_path):
    recs = round_records(run="运行-甲")
    data = b"\xef\xbb\xbf" + encode_records(recs)
    code, summary, emitted = run_bytes(tmp_path, data)
    assert code == 0
    assert summary["completed_by_epoch"][0]["run"] == "运行-甲"
    assert "运行-甲" in emitted


def test_crlf_and_no_final_newline_are_accepted(tmp_path):
    data = encode_records(round_records())
    data = data.replace(b"\n", b"\r\n").rstrip(b"\r\n")
    code, summary, _ = run_bytes(tmp_path, data)
    assert code == 0
    assert summary["completed"] == 1
    assert summary["total_lines"] == 5


# ---------------------------------------------------------------------------
# CLI failures
# ---------------------------------------------------------------------------


def test_missing_argument_outputs_json_and_exit_two():
    proc = subprocess.run(
        [sys.executable, str(TOOL)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert proc.returncode == 2
    assert proc.stderr == b""
    summary = json.loads(proc.stdout.decode("utf-8"))
    assert summary["exit_code"] == 2
    assert summary["failures"] == [{"line": None, "code": "usage"}]
    assert summary["failure_lines"] == []


def test_nonexistent_file_outputs_json_and_exit_two(tmp_path):
    missing = tmp_path / "does-not-exist.jsonl"
    proc = subprocess.run(
        [sys.executable, str(TOOL), str(missing)],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert proc.returncode == 2
    assert proc.stderr == b""
    summary = json.loads(proc.stdout.decode("utf-8"))
    assert summary["status"] == "invalid"
    assert summary["failures"] == [{"line": None, "code": "file_unreadable"}]
    assert summary["completed"] == 0


def test_incomplete_valid_rounds_without_anomaly_exit_one(tmp_path):
    recs = [
        record(1, "STATUS", "ready", index=0),
        record(2, "RIGHT", "entered", depth=1, index=0),
        record(3, "STATUS", "busy"),
    ]
    code, summary, _ = run_records(tmp_path, recs)
    assert code == 1
    assert summary["status"] == "incomplete"
    assert summary["completed"] == 0
    assert summary["valid_records"] == 3
    assert summary["failures"] == []
