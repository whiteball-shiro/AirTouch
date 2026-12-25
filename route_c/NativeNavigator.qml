import QtQuick 2.12

Item {
    id: nav
    property var rootView
    property var column: rootView
    property var path: findPath(column)
    property int depth: 0
    readonly property int index: path ? path.currentIndex : -1
    property int executions: 0
    property bool allowConfirm: false
    // Only a host adapter that knows the delegate model may authorize writes.
    property var classifyTarget: null
    property bool nativePress: false
    property bool sessionOpen: !!rootView && rootView.visible && rootView.opened
    property var pendingButton: null
    property var pendingColumn: null
    property int remaining: 0
    property int epoch: 0
    property string lastOutcome: "idle"
    onSessionOpenChanged: {
        confirmGuard.stop()
        epoch++
        column = rootView
        depth = 0
        pendingButton = null
        pendingColumn = null
        settle.stop()
        if (sessionOpen) startGuard.restart()
        else startGuard.stop()
    }
    Timer { id: startGuard; interval: 750 }
    Timer { id: confirmGuard; interval: 350 }
    Timer { id: moveGuard; interval: 300 }
    Rectangle {
        parent: nav.sessionOpen && nav.path ? nav.path.currentItem : null
        visible: !!parent && !startGuard.running
        anchors.fill: parent
        anchors.margins: 2
        color: "transparent"
        border.color: "#ffba32"
        border.width: 3
        radius: nav.depth === 0 ? 32 : 5
        z: 100
    }
    function findPath(c) {
        if (!c) return null
        // NVG.View exposes visual children through contentItem. Do not
        // descend into delegates or match another column's nested loader.
        var surface = c.contentItem || c
        if (!surface.children) return null
        for (var i=0; i<surface.children.length; ++i) {
            var group = surface.children[i]
            if (group instanceof PathView) return group
            if (!group.children) continue
            for (var j=0; j<group.children.length; ++j) {
                var v = group.children[j]
                if (v instanceof PathView) return v
            }
        }
        return null
    }
    function childOf(c, b) {
        if (!b || !b.checked || c.currentChecked !== b) return null
        for (var i=0; i<b.children.length; ++i) {
            var l = b.children[i]
            if (l instanceof Loader && l.status === Loader.Ready && l.item &&
                l.item.parentMenu === c && l.item.opened) return l.item
        }
        return null
    }
    function enter(c) {
        var p = findPath(c)
        if (!p || !p.currentItem || !p.count || c.opacity < 0.98) return "blocked"
        column = c
        depth++
        confirmGuard.restart()
        if (!allowConfirm) probeModel()
        return "entered"
    }
    Timer {
        id: settle
        interval: 50
        repeat: true
        onTriggered: {
            if (!nav.sessionOpen || !nav.pendingButton || nav.column !== nav.pendingColumn ||
                !nav.path || nav.path.currentItem !== nav.pendingButton || !nav.pendingButton.checked) {
                nav.lastOutcome = "unverified"
            } else if (nav.enter(nav.childOf(nav.column, nav.pendingButton)) === "entered") {
                nav.lastOutcome = "entered"
            } else if (--nav.remaining > 0) return
            else nav.lastOutcome = "timeout"
            nav.pendingColumn = nav.pendingButton = null
            stop()
        }
    }
    // Root delegates declare a Component bound to their own modelData.
    // Instantiate a hidden, detached copy without changing the live Loader.
    function inspectRoot(b, entry) {
        if (!sessionOpen || depth || column !== rootView || !path || path.moving ||
            !b || b !== path.currentItem || b.checked || b.down || !entry ||
            !entry.items || !(entry.items.count > 0)) return "skip"
        var factory = null
        for (var i = 0; i < b.children.length; ++i) {
            var loader = b.children[i]
            if (!(loader instanceof Loader) || !loader.sourceComponent) continue
            if (factory || loader.active || loader.item) return "ambiguous"
            factory = loader.sourceComponent
        }
        if (!factory || factory.status !== Component.Ready) return "missing"
        var copy = null
        try {
            copy = factory.createObject(null, {visible:false})
            if (!copy || copy.visible || copy.parentMenu !== rootView) return "invalid"
            return copy.parentItem === entry && path.currentItem === b && !b.checked &&
                !path.moving && sessionOpen ? "same" : "different"
        } finally {
            if (copy) copy.destroy()
        }
    }
    // Never log labels, paths or action data.
    property string lastProbe: ""
    function probeModel() {
        var token = [epoch, depth, index].join("/")
        if (token === lastProbe) return
        lastProbe = token
        try {
            var model = path.model
            var getter = typeof model.get === "function"
            var entry = model[index]
            if (!entry && getter) entry = model.get(index)
            var child = childOf(column, path.currentItem)
            if (!depth && !child && getter)
                console.log("MenuNav identity", token, inspectRoot(path.currentItem, entry))
            console.log("MenuNav model", token, "get", getter, "indexed", !!model[index],
                        "entry", !!entry, "items", entry ? typeof entry.items : "unknown",
                        "countType", entry && entry.items ? typeof entry.items.count : "unknown",
                        "same", !!child && !!entry && child.parentItem === entry)
        } catch (err) { console.log("MenuNav model", token, "unavailable") }
    }
    function navigate(action) {
        if (sessionOpen && action === "LEFT" && depth && (!column || !column.opened)) {
            column = rootView
            depth = 0
            return "reset"
        }
        if (!sessionOpen || !column || !column.opened || !path || !path.currentItem)
            return "inactive"
        if (action === "STATUS") {
            if (settle.running || startGuard.running || moveGuard.running || path.moving) return "busy"
            if (!allowConfirm) probeModel()
            return "ready"
        }
        if (settle.running || startGuard.running || moveGuard.running || path.moving) return "busy"
        if (action === "CONFIRM") {
            if (!allowConfirm) return "blocked"
            if (confirmGuard.running) return "busy"
        }
        var b = path.currentItem
        if (action === "LEFT") {
            if (!depth) return "root"
            var parentColumn = column.parentMenu
            if (!parentColumn || !parentColumn.opened || !findPath(parentColumn)) return "blocked"
            column = parentColumn
            depth--
            return "back"
        }
        if (action === "NEXT") {
            if (path.count <= 1) return "noop"
            if (column.currentChecked) column.currentChecked.checked = false
            path.currentIndex = (index+1) % path.count
            moveGuard.restart()
            return "selected"
        }
        if (action === "RIGHT" || (action === "CONFIRM" && b.checked))
            return enter(childOf(column, b))
        if (action !== "CONFIRM" || !b.enabled || !b.checkable || b.down) return "blocked"
        if (!nativePress) {
            if (typeof classifyTarget !== "function") return "blocked"
            var kind = classifyTarget(path, index, b)
            if (kind !== "folder" && kind !== "leaf") return "blocked"
        }
        pendingColumn = column
        pendingButton = b
        executions++
        b.checked = true
        if (sessionOpen && pendingButton && pendingButton.checked) {
            remaining = 20
            settle.start()
            return "pending"
        }
        pendingColumn = pendingButton = null
        moveGuard.restart()
        return "requested"
    }
}
