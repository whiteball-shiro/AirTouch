import QtQuick 2.12
import QtWebSockets 1.1
import NERvGear 1.0 as NVG

Item {
    id: link
    property bool navigating: false
    property var controller
    property string endpoint
    property string sessionKey
    property int lastId: 0
    property var armedItem: null
    property var armedPath: null
    property int armedId: -1
    property int armedEpoch: -1
    property int armedDepth: -1
    property int armedIndex: -1
    Timer { id: expiry; interval: 600; onTriggered: link.disarm() }
    function disarm() {
        expiry.stop()
        armedItem = armedPath = null
        armedId = -1
    }
    function dispatch(m) {
        var c = controller
        var match = expiry.running && m.statusId === armedId &&
            c.epoch === armedEpoch && c.depth === armedDepth && c.index === armedIndex &&
            armedPath && c.path === armedPath && armedItem && c.path.currentItem === armedItem
        disarm()
        if (m.action === "CONFIRM" && !match) return "target_changed"
        var before = c.index
        var result = c.navigate(m.action)
        if (m.action === "NEXT" && result === "selected" && before !== c.index) {
            try { NVG.SystemCall.playSound(NVG.SFX.FeedbackClick) }
            catch (err) { console.warn("MenuNav feedback unavailable") }
        }
        if (m.action === "STATUS" && result === "ready" && !focusOnly && c.allowConfirm) {
            armedItem = c.path.currentItem
            armedPath = c.path
            armedId = m.id
            armedEpoch = c.epoch
            armedDepth = c.depth
            armedIndex = c.index
            expiry.start()
        }
        return result
    }
    property bool enabledForSession: true
    property bool focusOnly: false
    Timer { id: closeTimer; interval: 100; onTriggered: wire.active = false }
    Timer {
        interval: 1800
        repeat: true
        running: link.enabledForSession && link.endpoint.length > 0
        onTriggered: if (wire.status === WebSocket.Error || wire.status === WebSocket.Closed) {
            wire.active = false
            wire.active = true
        }
    }
    WebSocket {
        id: wire
        url: link.endpoint
        onStatusChanged: { link.disarm(); link.navigating = false; if (status === WebSocket.Open) link.lastId = 0 }
        active: link.enabledForSession && link.endpoint.length > 0 && link.sessionKey.length >= 32
        onTextMessageReceived: {
            var m
            try { m = JSON.parse(message) } catch (err) { return }
            if (!m || m.key !== link.sessionKey || typeof m.id !== "number"
                    || m.id !== link.lastId + 1) return
            link.lastId = m.id
            if (m.action === "SHOW_ONLY") {
                link.disarm()
                var answer = "already-open"
                if (!link.controller.sessionOpen) {
                    try { NVG.SystemCall.showLauncher(); answer = "requested" }
                    catch (err) { answer = "unavailable" }
                }
                sendTextMessage(JSON.stringify({id:m.id,result:answer}))
                return
            }
            if (m.action === "CURSOR" || m.action === "GESTURE") {
                link.disarm()
                link.navigating = m.action === "GESTURE"
                sendTextMessage(JSON.stringify({id:m.id,result:"mode"}))
                return
            }
            var allowed = link.navigating ? ["STATUS","NEXT","LEFT","CONFIRM"] : []
            var stale = link.controller.epoch !== undefined && m.action !== "STATUS" &&
                        m.epoch !== link.controller.epoch
            if (stale || allowed.indexOf(m.action) < 0) link.disarm()
            var outcome = stale ? "stale" : allowed.indexOf(m.action) < 0 ? "invalid"
                        : link.dispatch(m)
            sendTextMessage(JSON.stringify({id:m.id, result:outcome,
                epoch:link.controller.epoch, depth:link.controller.depth, index:link.controller.index,
                executions:link.controller.executions}))
            if (outcome === "closed") closeTimer.start()
        }
    }
}

