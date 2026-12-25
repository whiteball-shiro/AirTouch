"""Offscreen three-level fake menu regressions for route_c/NativeNavigator.qml.

DSH-004 baseline: aecdbba (NativeNavigator.qml / MockHost.qml / check_host.py).
Only synthetic Qt Quick items are created in a private temporary directory.
No real menu, service, network, camera, desktop input, theme installation or
application launch is used. Leaf ``checked=true`` only increments in-memory
counters in the generated host.

Run:
    .venv-nav/Scripts/python.exe -B -m unittest discover -s tests -p test_nav_tree.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

# Must be set before PyQt5 initializes QGuiApplication.
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_QUICK_BACKEND"] = "software"

from PyQt5 import sip
from PyQt5.QtCore import QUrl
from PyQt5.QtGui import QGuiApplication
from PyQt5.QtQml import QQmlComponent, QQmlEngine
from PyQt5.QtTest import QTest


ROOT = Path(__file__).resolve().parents[1]
NATIVE_NAVIGATOR = ROOT / "route_c" / "NativeNavigator.qml"

# Three columns: host/root -> Level1 -> Level2. Only kind == "leaf" increments
# simulated launches; kind == "dir" merely toggles a Loader (possibly empty).
ROOT_MODEL = [
    {
        "label": "A",
        "kind": "dir",
        "children": [
            {
                "label": "B",
                "kind": "dir",
                "children": [
                    {"label": "B0", "kind": "leaf"},
                    {"label": "B1", "kind": "leaf"},
                    {"label": "B2", "kind": "leaf"},
                ],
            },
            {"label": "A1", "kind": "leaf"},
            {"label": "E1", "kind": "dir", "children": []},
            {
                "label": "C",
                "kind": "dir",
                "children": [{"label": "C0", "kind": "leaf"}],
            },
        ],
    },
    {"label": "R1", "kind": "leaf"},
    {"label": "ER", "kind": "dir", "children": []},
    {
        "label": "D",
        "kind": "dir",
        "children": [{"label": "D0", "kind": "leaf"}],
    },
]


def _leaf_handler() -> str:
    # Shared shape used by all three levels: a leaf is the only thing that
    # simulates business execution; directories only manipulate their Loader.
    return """
    onCheckedChanged: {
        if (checked) {
            if (modelData.kind === "leaf") {
                hostRef.recordLaunch(modelData.label)
                checked = false
            } else {
                column.currentChecked = button
            }
        } else if (column.currentChecked === button) {
            column.currentChecked = null
        }
    }
"""


LEVEL2_QML = """import QtQuick 2.12
import QtQuick.Controls 2.12
Item {
    id: column
    property int level: 2
    property var parentMenu: null
    property var hostRef: null
    property bool opened: visible && !(hostRef && hostRef.holdExpansion)
    property var currentChecked: null
    property var itemsModel: []
    property alias listView: itemMenu
    readonly property Item contentItem: surface
    width: 80; height: 300
    visible: true; opacity: 1
    Item {
        id: surface
        anchors.fill: parent
        PathView {
            id: itemMenu
            anchors.fill: parent
            model: column.itemsModel
            path: Path { startX: 40; startY: 30; PathLine { x: 40; y: 300 } }
            delegate: Button {
                id: button
                checkable: true
                text: modelData.label
                __LEAF_HANDLER__
            }
        }
    }
}
""".replace("__LEAF_HANDLER__", _leaf_handler())


LEVEL1_QML = """import QtQuick 2.12
import QtQuick.Controls 2.12
Item {
    id: column
    property int level: 1
    property var parentMenu: null
    property var hostRef: null
    property bool opened: visible && !(hostRef && hostRef.holdExpansion)
    property var currentChecked: null
    property var itemsModel: []
    property alias listView: itemMenu
    readonly property Item contentItem: surface
    width: 80; height: 300
    visible: true; opacity: 1
    Item {
        id: surface
        anchors.fill: parent
        PathView {
            id: itemMenu
            anchors.fill: parent
            model: column.itemsModel
            path: Path { startX: 40; startY: 30; PathLine { x: 40; y: 300 } }
            delegate: Button {
                id: button
                checkable: true
                text: modelData.label
                Loader {
                    id: childLoader
                    active: false
                    sourceComponent: Component {
                        Level2 {
                            parentMenu: column
                            hostRef: column.hostRef
                            itemsModel: modelData.children || []
                        }
                    }
                }
                onCheckedChanged: {
                    if (checked) {
                        if (modelData.kind === "leaf") {
                            hostRef.recordLaunch(modelData.label)
                            checked = false
                        } else {
                            column.currentChecked = button
                            childLoader.active = true
                        }
                    } else {
                        if (column.currentChecked === button)
                            column.currentChecked = null
                        childLoader.active = false
                    }
                }
            }
        }
    }
}
"""


TREE_HOST_QML = """import QtQuick 2.12
import QtQuick.Controls 2.12
Item {
    id: host
    width: 480; height: 350
    property int level: 0
    property bool opened: false
    property bool holdExpansion: false
    property var currentChecked: null
    property int launches: 0
    property int confirmRequests: 0
    property var counts: ({})
    property string lastLaunch: ""
    property var nav: navigator
    property alias rootList: rootList
    readonly property Item contentItem: surface
    readonly property var rootModel: __ROOT_MODEL__

    function run(action) { return navigator.navigate(action) }
    function recordLaunch(label) {
        var next = {}
        for (var k in host.counts) next[k] = host.counts[k]
        next[label] = (next[label] || 0) + 1
        host.counts = next
        host.launches = host.launches + 1
        host.lastLaunch = label
    }
    function countFor(label) { return host.counts[label] || 0 }
    function getDepth() { return navigator.depth }
    function getIndex() { return navigator.index }
    function getExecutions() { return navigator.executions }
    function getEpoch() { return navigator.epoch }
    function getOutcome() { return navigator.lastOutcome }
    function getColumnLevel() {
        try {
            if (!navigator.column) return -1
            return navigator.column.level === undefined ? 0 : navigator.column.level
        } catch (e) { return -2 }
    }
    function getCheckedLabel() {
        try { return host.currentChecked ? host.currentChecked.text : "" }
        catch (e) { return "<error>" }
    }
    function getColumnCheckedLabel() {
        try {
            return navigator.column && navigator.column.currentChecked
                ? navigator.column.currentChecked.text : ""
        } catch (e) { return "<error>" }
    }
    function getCurrentLabel() {
        try {
            return navigator.path && navigator.path.currentItem
                ? navigator.path.currentItem.text : ""
        } catch (e) { return "<error>" }
    }
    function getRootLabel() {
        return rootList.currentItem ? rootList.currentItem.text : ""
    }
    function collapseRoot() {
        if (host.currentChecked) {
            var b = host.currentChecked
            b.checked = false
        }
    }
    function setRootIndex(i) { rootList.currentIndex = i }

    Item {
        id: surface
        anchors.fill: parent
        PathView {
            id: rootList
            anchors.fill: parent
            model: host.rootModel
            path: Path { startX: 40; startY: 30; PathLine { x: 40; y: 300 } }
            delegate: Button {
                id: button
                checkable: true
                text: modelData.label
                Loader {
                    id: childLoader
                    active: false
                    sourceComponent: Component {
                        Level1 {
                            parentMenu: host
                            hostRef: host
                            itemsModel: modelData.children || []
                        }
                    }
                }
                onCheckedChanged: {
                    if (checked) {
                        if (modelData.kind === "leaf") {
                            host.recordLaunch(modelData.label)
                            checked = false
                        } else {
                            host.currentChecked = button
                            host.confirmRequests = host.confirmRequests + 1
                            childLoader.active = true
                        }
                    } else {
                        if (host.currentChecked === button)
                            host.currentChecked = null
                        childLoader.active = false
                    }
                }
            }
        }
    }

    NativeNavigator {
        id: navigator
        rootView: host
        allowConfirm: true
        classifyTarget: function(p, i, b) {
            var item = p.model[i]
            if (!item) return "unknown"
            if (item.kind === "leaf") return "leaf"
            return item.kind === "dir" && item.children.length ? "folder" : "empty"
        }
    }
}
""".replace("__ROOT_MODEL__", json.dumps(ROOT_MODEL, separators=(",", ":")))


def _ensure_app() -> None:
    global _APP
    if QGuiApplication.instance() is None:
        _APP = QGuiApplication(["AirTouchTests"])


class NavTreeHarness:
    """Builds a fresh three-column synthetic host in a private temp dir."""

    def __init__(self, testcase: unittest.TestCase) -> None:
        _ensure_app()
        self._tmp = tempfile.TemporaryDirectory(prefix="menunav_tree_")
        testcase.addCleanup(self.close)
        self.dir = Path(self._tmp.name)
        shutil.copyfile(NATIVE_NAVIGATOR, self.dir / "NativeNavigator.qml")
        (self.dir / "Level2.qml").write_text(LEVEL2_QML, encoding="utf-8")
        (self.dir / "Level1.qml").write_text(LEVEL1_QML, encoding="utf-8")
        host_qml = self.dir / "TreeHost.qml"
        host_qml.write_text(TREE_HOST_QML, encoding="utf-8")
        self.engine = QQmlEngine()
        self.component = QQmlComponent(self.engine, QUrl.fromLocalFile(str(host_qml)))
        if not self.component.isReady():
            raise AssertionError("QML not ready: " + self.component.errorString())
        self.host = self.component.create()
        if self.host is None:
            raise AssertionError("QML create failed: " + self.component.errorString())
        QTest.qWait(30)

    def close(self) -> None:
        host, engine = self.host, self.engine
        self.host = None
        self.engine = None
        self.component = None
        if host is not None and not sip.isdeleted(host):
            sip.delete(host)
        if engine is not None and not sip.isdeleted(engine):
            sip.delete(engine)
        QTest.qWait(0)
        self._tmp.cleanup()

    # -- actions / observations -------------------------------------------
    def run(self, action: str):
        return self.host.run(action)

    def wait(self, ms: int) -> None:
        QTest.qWait(ms)

    def open_ready(self) -> None:
        self.host.setProperty("opened", True)
        self.wait(820)
        assert self.run("STATUS") == "ready", "session did not become ready after start guard"

    @property
    def depth(self) -> int:
        return int(self.host.getDepth())

    @property
    def index(self) -> int:
        return int(self.host.getIndex())

    @property
    def launches(self) -> int:
        return int(self.host.property("launches"))

    @property
    def confirm_requests(self) -> int:
        return int(self.host.property("confirmRequests"))

    @property
    def nav_executions(self) -> int:
        return int(self.host.getExecutions())

    @property
    def epoch(self) -> int:
        return int(self.host.getEpoch())

    @property
    def outcome(self) -> str:
        return str(self.host.getOutcome())

    @property
    def level(self) -> int:
        return int(self.host.getColumnLevel())

    def count(self, label: str) -> int:
        return int(self.host.countFor(label))

    def getCurrentLabel(self) -> str:
        return str(self.host.getCurrentLabel())

    @property
    def last_launch(self) -> str:
        return str(self.host.property("lastLaunch"))


class NativeNavTreeTests(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self.h = NavTreeHarness(self)

    # -- RIGHT safety ------------------------------------------------------

    def test_right_on_unexpanded_directory_and_leaf_has_zero_execution(self):
        h = self.h
        h.open_ready()
        self.assertEqual((h.depth, h.index, h.level), (0, 0, 0))
        self.assertEqual(h.run("RIGHT"), "blocked")  # unexpanded dir A
        self.assertEqual((h.depth, h.index, h.launches, h.nav_executions), (0, 0, 0, 0))
        self.assertEqual(h.count("A1"), 0)

        self.assertEqual(h.run("NEXT"), "selected")
        h.wait(320)
        self.assertEqual((h.depth, h.index), (0, 1))
        self.assertEqual(h.run("RIGHT"), "blocked")  # executable leaf R1
        self.assertEqual((h.depth, h.index, h.launches, h.nav_executions), (0, 1, 0, 0))
        self.assertEqual(h.count("R1"), 0)
        for label in ("A1", "B0", "B1", "B2", "C0", "D0"):
            self.assertEqual(h.count(label), 0, label)

    def test_right_on_unexpanded_empty_directory_has_zero_execution(self):
        h = self.h
        h.open_ready()
        h.host.setProperty("holdExpansion", True)
        # ER is root index 2; reach it without confirming anything.
        self.assertEqual(h.run("NEXT"), "selected")
        h.wait(320)
        self.assertEqual(h.run("NEXT"), "selected")
        h.wait(320)
        self.assertEqual((h.depth, h.index), (0, 2))
        self.assertEqual(h.run("RIGHT"), "blocked")
        self.assertEqual((h.depth, h.launches, h.nav_executions), (0, 0, 0))

    # -- nested navigation ------------------------------------------------

    def test_two_nested_entries_two_returns_keep_per_level_indexes(self):
        h = self.h
        h.open_ready()

        self.assertEqual(h.run("CONFIRM"), "pending")  # expand A
        self.assertEqual(h.run("CONFIRM"), "busy")  # waiting for expansion
        self.assertEqual(h.run("STATUS"), "busy")
        h.wait(120)
        self.assertEqual((h.depth, h.index, h.level, h.launches), (1, 0, 1, 0))
        self.assertEqual(h.outcome, "entered")
        self.assertEqual(h.run("CONFIRM"), "busy")  # confirm guard just started

        h.wait(300)
        self.assertEqual(h.run("CONFIRM"), "pending")  # expand B
        h.wait(120)
        self.assertEqual((h.depth, h.index, h.level, h.launches), (2, 0, 2, 0))

        self.assertEqual(h.run("NEXT"), "selected")
        self.assertEqual(h.run("NEXT"), "busy")
        h.wait(320)
        self.assertEqual((h.depth, h.index, h.level), (2, 1, 2))
        self.assertEqual(h.getCurrentLabel(), "B1")

        self.assertEqual(h.run("LEFT"), "back")
        self.assertEqual((h.depth, h.index, h.level), (1, 0, 1))
        self.assertEqual(h.getCurrentLabel(), "B")
        self.assertEqual(h.run("LEFT"), "back")
        self.assertEqual((h.depth, h.index, h.level), (0, 0, 0))
        self.assertEqual(h.getCurrentLabel(), "A")
        self.assertEqual(h.launches, 0)
        for label in ("A1", "B0", "B1", "B2", "C0", "D0"):
            self.assertEqual(h.count(label), 0, label)

        # RIGHT may re-enter columns already expanded; indexes are per level.
        self.assertEqual(h.run("RIGHT"), "entered")
        self.assertEqual((h.depth, h.index, h.level), (1, 0, 1))
        self.assertEqual(h.run("RIGHT"), "entered")
        self.assertEqual((h.depth, h.index, h.level), (2, 1, 2))
        self.assertEqual(h.getCurrentLabel(), "B1")
        self.assertEqual(h.run("LEFT"), "back")
        self.assertEqual((h.depth, h.index), (1, 0))
        self.assertEqual(h.run("LEFT"), "back")
        self.assertEqual((h.depth, h.index), (0, 0))
        self.assertEqual(h.launches, 0)

    def test_leaf_executes_once_and_counts_are_per_leaf(self):
        h = self.h
        h.open_ready()
        self.assertEqual(h.run("NEXT"), "selected")
        h.wait(320)
        self.assertEqual(h.index, 1)
        self.assertEqual(h.run("CONFIRM"), "requested")
        self.assertEqual((h.launches, h.nav_executions, h.count("R1")), (1, 1, 1))
        self.assertEqual(h.last_launch, "R1")
        self.assertEqual(h.run("CONFIRM"), "busy")  # move guard after execution
        h.wait(320)
        self.assertEqual((h.launches, h.count("R1"), h.count("A1")), (1, 1, 0))

    def test_container_confirmations_do_not_launch_business_leaf(self):
        h = self.h
        h.open_ready()
        self.assertEqual(h.run("CONFIRM"), "pending")
        h.wait(120)
        self.assertEqual((h.depth, h.index, h.level, h.launches), (1, 0, 1, 0))
        self.assertEqual(h.run("LEFT"), "back")
        self.assertEqual(h.run("RIGHT"), "entered")  # A already expanded
        self.assertEqual((h.depth, h.index, h.launches), (1, 0, 0))
        self.assertEqual(h.run("LEFT"), "back")
        self.assertEqual(h.launches, 0)
        # Native navigator's own counter counts checked-write requests,
        # including directory expansion; the simulated launch count stays 0.
        self.assertEqual(h.nav_executions, 1)
        self.assertEqual(h.confirm_requests, 1)

    # -- empty directory --------------------------------------------------

    def test_empty_directory_confirm_never_launches_and_recovers(self):
        h = self.h
        h.open_ready()
        h.host.setProperty("holdExpansion", False)
        # Reach empty root directory ER (index 2).
        self.assertEqual(h.run("NEXT"), "selected")
        h.wait(320)
        self.assertEqual(h.run("NEXT"), "selected")
        h.wait(320)
        self.assertEqual(h.index, 2)
        started = h.run("CONFIRM")
        self.assertEqual(started, "blocked")
        self.assertEqual(h.nav_executions, 0)
        self.assertEqual(h.launches, 0)
        self.assertEqual(h.count("ER"), 0)
        self.assertEqual((h.depth, h.index), (0, 2))
        self.assertEqual(h.run("STATUS"), "ready")
        self.assertEqual(h.run("NEXT"), "selected")
        h.wait(320)
        self.assertEqual((h.depth, h.index, h.launches), (0, 3, 0))

    # -- close/reopen races ----------------------------------------------

    def test_close_while_waiting_for_expansion_then_reopen_is_clean(self):
        h = self.h
        h.host.setProperty("holdExpansion", True)
        h.open_ready()
        old_epoch = h.epoch
        self.assertEqual(h.run("CONFIRM"), "pending")
        h.wait(70)  # settle timer has run at least once, child not opened yet
        self.assertEqual(h.run("STATUS"), "busy")
        h.host.setProperty("opened", False)
        h.wait(30)
        self.assertEqual(h.run("STATUS"), "inactive")
        self.assertGreater(h.epoch, old_epoch)

        self.assertEqual(h.run("CONFIRM"), "inactive")
        h.host.setProperty("opened", True)
        reopened_epoch = h.epoch
        self.assertEqual(h.run("RIGHT"), "busy")  # fresh start guard
        self.assertEqual(h.run("STATUS"), "busy")
        h.wait(820)
        self.assertEqual(h.run("STATUS"), "ready")
        self.assertEqual((h.depth, h.index, h.level, h.launches), (0, 0, 0, 0))

        # Let the abandoned old expansion become visible now.  Its pending
        # settle timer must not fire into the new session/epoch.
        h.host.setProperty("holdExpansion", False)
        h.wait(180)
        self.assertEqual((h.depth, h.index, h.level, h.launches), (0, 0, 0, 0))
        self.assertEqual(h.epoch, reopened_epoch)
        self.assertEqual(h.count("A1"), 0)
        # Current session may enter the already expanded column via RIGHT.
        self.assertEqual(h.run("RIGHT"), "entered")
        self.assertEqual((h.depth, h.index, h.level, h.launches), (1, 0, 1, 0))

    # -- parent destruction ------------------------------------------------

    def test_destroy_parent_directory_while_in_child_resets_via_left(self):
        h = self.h
        h.open_ready()
        self.assertEqual(h.run("CONFIRM"), "pending")
        h.wait(120)
        self.assertEqual(h.depth, 1)
        h.host.collapseRoot()  # destroys Level1 (current column)
        h.wait(30)
        got = h.run("LEFT")
        self.assertEqual(got, "reset")
        self.assertEqual((h.depth, h.level, h.launches), (0, 0, 0))
        self.assertEqual(h.run("STATUS"), "ready")
        # Root is usable again; destroyed expansion must not be RIGHT-entered.
        self.assertEqual(h.run("RIGHT"), "blocked")
        self.assertEqual(h.launches, 0)

    def test_destroy_grandparent_while_in_grandchild_resets_via_left(self):
        h = self.h
        h.open_ready()
        self.assertEqual(h.run("CONFIRM"), "pending")
        h.wait(120)
        self.assertEqual(h.run("CONFIRM"), "busy")  # entering A restarted guard
        h.wait(300)
        self.assertEqual(h.run("CONFIRM"), "pending")
        h.wait(120)
        self.assertEqual((h.depth, h.level), (2, 2))
        h.host.collapseRoot()  # destroys Level1 and active Level2 together
        h.wait(30)
        got = h.run("LEFT")
        self.assertEqual(got, "reset")
        self.assertEqual((h.depth, h.level, h.launches), (0, 0, 0))
        self.assertEqual(h.run("STATUS"), "ready")
        self.assertEqual(h.run("NEXT"), "selected")
        h.wait(320)
        self.assertEqual((h.depth, h.index), (0, 1))
        self.assertEqual(h.run("CONFIRM"), "requested")  # fresh root leaf R1
        self.assertEqual((h.launches, h.count("R1")), (1, 1))

    # -- repeated confirmation during animation guards --------------------

    def test_repeated_confirm_during_enter_animation_is_busy_and_no_execution(self):
        h = self.h
        h.open_ready()
        self.assertEqual(h.run("CONFIRM"), "pending")  # expand/enter A
        h.wait(120)
        self.assertEqual((h.depth, h.level, h.index), (1, 1, 0))
        self.assertEqual(h.getCurrentLabel(), "B")

        # Move inside A to executable leaf A1 while keeping A expanded.
        self.assertEqual(h.run("NEXT"), "selected")
        h.wait(320)
        self.assertEqual((h.depth, h.index), (1, 1))
        self.assertEqual(h.run("LEFT"), "back")
        self.assertEqual((h.depth, h.index), (0, 0))

        # RIGHT re-enters already-expanded A and restarts the 350 ms guard.
        self.assertEqual(h.run("RIGHT"), "entered")
        self.assertEqual((h.depth, h.index, h.level), (1, 1, 1))
        for i in range(5):
            self.assertEqual(h.run("CONFIRM"), "busy", f"repeat {i}")
            self.assertEqual((h.launches, h.count("A1")), (0, 0))
        h.wait(160)
        self.assertEqual(h.run("CONFIRM"), "busy")
        self.assertEqual((h.launches, h.count("A1")), (0, 0))
        h.wait(240)
        self.assertEqual(h.run("STATUS"), "ready")
        self.assertEqual(h.run("CONFIRM"), "requested")
        self.assertEqual((h.launches, h.count("A1")), (1, 1))
        # Immediately repeating after the requested leaf is blocked by move guard.
        self.assertEqual(h.run("CONFIRM"), "busy")
        h.wait(100)
        self.assertEqual((h.launches, h.count("A1")), (1, 1))

    def test_repeated_confirm_while_pending_expansion_is_busy(self):
        h = self.h
        h.host.setProperty("holdExpansion", True)
        h.open_ready()
        self.assertEqual(h.run("CONFIRM"), "pending")
        for i in range(8):
            self.assertEqual(h.run("CONFIRM"), "busy", f"repeat {i}")
        self.assertEqual((h.depth, h.launches, h.nav_executions), (0, 0, 1))
        h.wait(1100)
        # Held child never reached opened=true: settlement timed out safely.
        self.assertEqual((h.depth, h.launches, h.nav_executions), (0, 0, 1))
        self.assertEqual(h.outcome, "timeout")
        self.assertEqual(h.run("STATUS"), "ready")


if __name__ == "__main__":
    unittest.main()
