#!/usr/bin/env python3
"""Offline acceptance audit for native MenuNav JSONL logs.

Usage:
    python tools/menunav_audit.py FILE

The tool uses only the Python standard library, reads only FILE, and emits one
JSON summary on stdout. It never prints input records. Exit codes:

    0  at least one complete sequence and no data anomaly
    1  no data anomaly, but no complete sequence
    2  data anomaly or a forbidden action

See coordination/reviews/DSH-003.md for the accepted state machine and schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import sys
from typing import Any


TOOL_NAME = "menunav_audit"
SCHEMA_VERSION = 1

REQUIRED_FIELDS = (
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

ALLOWED_ACTIONS = frozenset({"STATUS", "RIGHT", "LEFT", "NEXT"})

# These outcomes end the current epoch. Generic unexpected outcomes also reset
# progress, but these are remembered as terminal so a later record with the
# same epoch cannot revive a closed/disconnected session.
TERMINAL_RESULTS = frozenset(
    {"closed", "disconnected", "disconnect", "offline", "eof"}
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_ms(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


@dataclass
class EpochProgress:
    """Progress of one attempt inside one (run, connection, epoch).

    phase:
        0  no armed root observation
        1  armed: STATUS ready at root index root_idx
        2  RIGHT entered at depth 1
        3  LEFT back at root index root_idx
        4  NEXT selected at root new_idx; awaiting final STATUS ready
    """

    phase: int = 0
    root_idx: int | None = None
    new_idx: int | None = None

    def reset(self) -> None:
        self.phase = 0
        self.root_idx = None
        self.new_idx = None


@dataclass
class GroupState:
    """Per (run, connection) ordering, timing and epoch state."""

    next_id: int = 1
    last_ms: int | float | None = None
    epochs: dict[int, EpochProgress] = field(default_factory=dict)
    closed_epochs: set[int] = field(default_factory=set)
    completed: dict[int, int] = field(default_factory=dict)

    def reset_progress(self) -> None:
        """Interrupt every in-flight sequence without erasing completed counts."""
        self.epochs.clear()

    def epoch(self, epoch: int) -> EpochProgress:
        state = self.epochs.get(epoch)
        if state is None:
            state = EpochProgress()
            self.epochs[epoch] = state
        return state

    def apply(self, epoch: int, action: str, result: str, depth: int, index: int) -> None:
        if epoch in self.closed_epochs:
            return
        state = self.epoch(epoch)

        if result in TERMINAL_RESULTS:
            state.reset()
            self.closed_epochs.add(epoch)
            self.epochs.pop(epoch, None)
            return

        if action == "STATUS":
            if result == "busy":
                # Polling may report busy between any two valid transitions.
                return
            if result != "ready":
                state.reset()
                return
            if depth != 0:
                # Only a root-column ready is evidence about the root cursor.
                # Non-root STATUS ready is harmless polling noise.
                return
            if state.phase == 4:
                if index == state.new_idx:
                    self.completed[epoch] = self.completed.get(epoch, 0) + 1
                    state.reset()
                    state.phase = 1
                    state.root_idx = index
                else:
                    # A different root observation cannot confirm the round,
                    # but it can arm a fresh round at the observed index.
                    state.reset()
                    state.phase = 1
                    state.root_idx = index
                return
            if state.phase in (0, 1):
                state.reset()
                state.phase = 1
                state.root_idx = index
                return
            # phase 2/3: an interleaved STATUS ready is allowed noise and
            # must not discard already verified RIGHT/LEFT progress.
            return

        if action == "RIGHT":
            if state.phase == 1 and result == "entered" and depth == 1:
                state.phase = 2
            else:
                state.reset()
            return

        if action == "LEFT":
            if (
                state.phase == 2
                and result == "back"
                and depth == 0
                and index == state.root_idx
            ):
                state.phase = 3
            else:
                state.reset()
            return

        if action == "NEXT":
            if (
                state.phase == 3
                and result == "selected"
                and depth == 0
                and state.root_idx is not None
                and index != state.root_idx
            ):
                state.phase = 4
                state.new_idx = index
            else:
                state.reset()
            return


class Audit:
    def __init__(self) -> None:
        self.total_lines = 0
        self.valid_records = 0
        self.groups: dict[tuple[str, int], GroupState] = {}
        self.failures: list[dict[str, Any]] = []

    # -- bookkeeping -------------------------------------------------------
    def _failure(self, line: int | None, code: str, **details: Any) -> None:
        entry: dict[str, Any] = {"line": line, "code": code}
        for key, value in details.items():
            if value is not None:
                entry[key] = value
        self.failures.append(entry)

    def _group(self, run: str, connection: int) -> GroupState:
        key = (run, connection)
        group = self.groups.get(key)
        if group is None:
            group = GroupState()
            self.groups[key] = group
        return group

    def _known_group(self, obj: Any) -> GroupState | None:
        if not isinstance(obj, dict):
            return None
        run = obj.get("run")
        connection = obj.get("connection")
        if isinstance(run, str) and _is_int(connection):
            return self._group(run, connection)
        return None

    def _resync_valid_ordering(self, group: GroupState, obj: dict[str, Any]) -> None:
        """After an anomalous record, avoid cascading id/time failures.

        The anomalous record still interrupts progress. If it carries a usable
        id / ms, the next well-formed record is checked relative to it.
        """
        rec_id = obj.get("id")
        if _is_int(rec_id) and rec_id >= 1:
            group.next_id = rec_id + 1
        ms = obj.get("ms")
        if _is_ms(ms) and ms >= 0:
            group.last_ms = ms

    def _interrupt_all(self) -> None:
        # A corrupt line that cannot be attributed to a group might belong to
        # any of them; do not allow any partial sequence to survive it.
        for group in self.groups.values():
            group.reset_progress()

    # -- input -------------------------------------------------------------
    def feed_raw(self, line_no: int, raw: bytes) -> None:
        self.total_lines += 1
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            self._failure(line_no, "invalid_utf8")
            self._interrupt_all()
            return
        if line_no == 1 and text.startswith("\ufeff"):
            text = text[1:]
        try:
            obj = json.loads(
                text,
                parse_constant=lambda _constant: (_ for _ in ()).throw(ValueError()),
            )
        except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
            self._failure(line_no, "invalid_json")
            self._interrupt_all()
            return
        self.feed_object(line_no, obj)

    def feed_object(self, line_no: int, obj: Any) -> None:
        if not isinstance(obj, dict):
            self._failure(line_no, "not_object")
            self._interrupt_all()
            return

        # Structural validation. Never include input values in failure data.
        for name in REQUIRED_FIELDS:
            if name not in obj:
                self._failure(line_no, "missing_field", field=name)
                group = self._known_group(obj)
                if group is not None:
                    group.reset_progress()
                    self._resync_valid_ordering(group, obj)
                else:
                    self._interrupt_all()
                return

        def invalid_type(field: str, value: Any) -> None:
            self._failure(line_no, "invalid_type", field=field)
            group = self._known_group(obj)
            if group is not None:
                group.reset_progress()
                self._resync_valid_ordering(group, obj)
            else:
                self._interrupt_all()

        if not isinstance(obj["run"], str):
            invalid_type("run", obj["run"])
            return
        if not _is_int(obj["connection"]):
            invalid_type("connection", obj["connection"])
            return
        if not isinstance(obj["action"], str):
            invalid_type("action", obj["action"])
            return
        if not isinstance(obj["result"], str):
            invalid_type("result", obj["result"])
            return
        if not _is_int(obj["id"]):
            invalid_type("id", obj["id"])
            return
        for name in ("epoch", "depth", "index"):
            if not _is_int(obj[name]):
                invalid_type(name, obj[name])
                return
        if not _is_int(obj["executions"]):
            invalid_type("executions", obj["executions"])
            return
        if not _is_ms(obj["ms"]):
            invalid_type("ms", obj["ms"])
            return

        def invalid_value(field: str) -> None:
            self._failure(line_no, "invalid_value", field=field)
            group = self._known_group(obj)
            if group is not None:
                group.reset_progress()
                self._resync_valid_ordering(group, obj)
            else:
                self._interrupt_all()

        if obj["id"] < 1:
            invalid_value("id")
            return
        if obj["ms"] < 0:
            invalid_value("ms")
            return
        for name in ("epoch", "depth", "index"):
            if obj[name] < 0:
                invalid_value(name)
                return

        run: str = obj["run"]
        connection: int = obj["connection"]
        rec_id: int = obj["id"]
        action: str = obj["action"]
        result: str = obj["result"]
        epoch: int = obj["epoch"]
        depth: int = obj["depth"]
        index: int = obj["index"]
        ms: int | float = obj["ms"]
        group = self._group(run, connection)

        if rec_id != group.next_id:
            self._failure(
                line_no,
                "id_out_of_order",
                expected=group.next_id,
                got=rec_id,
            )
            group.reset_progress()
            group.next_id = rec_id + 1
            group.last_ms = ms
            return
        group.next_id = rec_id + 1

        if group.last_ms is not None and ms < group.last_ms:
            self._failure(line_no, "time_regression")
            group.reset_progress()
            group.last_ms = ms
            return
        group.last_ms = ms

        if obj["executions"] != 0:
            self._failure(line_no, "executions_nonzero")
            group.reset_progress()
            return

        if action not in ALLOWED_ACTIONS:
            self._failure(line_no, "forbidden_action")
            group.reset_progress()
            return

        self.valid_records += 1
        group.apply(epoch, action, result, depth, index)

    # -- report ------------------------------------------------------------
    def summary(self, file_label: str) -> dict[str, Any]:
        completed_by_epoch: list[dict[str, Any]] = []
        completed_total = 0
        for (run, connection), group in sorted(self.groups.items()):
            for epoch, count in sorted(group.completed.items()):
                if count <= 0:
                    continue
                completed_by_epoch.append(
                    {
                        "run": run,
                        "connection": connection,
                        "epoch": epoch,
                        "completed": count,
                    }
                )
                completed_total += count

        if self.failures:
            exit_code = 2
            status = "invalid"
        elif completed_total >= 1:
            exit_code = 0
            status = "passed"
        else:
            exit_code = 1
            status = "incomplete"

        return {
            "tool": TOOL_NAME,
            "schema": SCHEMA_VERSION,
            "file": file_label,
            "status": status,
            "exit_code": exit_code,
            "total_lines": self.total_lines,
            "valid_records": self.valid_records,
            "completed": completed_total,
            "completed_by_epoch": completed_by_epoch,
            "failures": self.failures,
            "failure_lines": [entry["line"] for entry in self.failures if entry["line"] is not None],
        }


def audit_bytes(data: bytes, file_label: str = "<memory>") -> tuple[int, dict[str, Any]]:
    """Pure helper used by tests and the CLI."""
    audit = Audit()
    for line_no, raw in enumerate(data.splitlines(keepends=True), start=1):
        audit.feed_raw(line_no, raw)
    summary = audit.summary(file_label)
    return summary["exit_code"], summary


def emit(summary: dict[str, Any]) -> None:
    text = json.dumps(summary, ensure_ascii=False, separators=(",", ":")) + "\n"
    sys.stdout.buffer.write(text.encode("utf-8"))
    sys.stdout.buffer.flush()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        summary = {
            "tool": TOOL_NAME,
            "schema": SCHEMA_VERSION,
            "file": None,
            "status": "invalid",
            "exit_code": 2,
            "total_lines": 0,
            "valid_records": 0,
            "completed": 0,
            "completed_by_epoch": [],
            "failures": [{"line": None, "code": "usage"}],
            "failure_lines": [],
        }
        emit(summary)
        return 2

    path = args[0]
    audit = Audit()
    try:
        with open(path, "rb") as handle:
            for line_no, raw in enumerate(handle, start=1):
                audit.feed_raw(line_no, raw)
    except OSError:
        audit._failure(None, "file_unreadable")
    summary = audit.summary(path)
    emit(summary)
    return int(summary["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
