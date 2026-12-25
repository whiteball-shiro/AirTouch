// Snapshot only non-empty folders. Never turn a missing items object into a leaf.
function capture(path, index, button) {
    try {
        if (!path || !button || path.moving || path.currentItem !== button ||
                index !== path.currentIndex || index < 0 || index >= path.count ||
                Math.floor(index) !== index || !path.model ||
                typeof path.model.get !== "function") return null
        var model = path.model
        var entry = model.get(index)
        var items = entry && entry.items
        if (!items || typeof items.count !== "number" || !isFinite(items.count) ||
                items.count <= 0 || Math.floor(items.count) !== items.count) return null
        if ((button.index !== undefined && button.index !== index) ||
            (button.modelData !== undefined && button.modelData !== entry)) return null
        // Plain JS fixtures expose value data. Never serialize native QObject trees.
        var action = entry.action
        var plain = typeof items.get !== "function"
        return {count:items.count, type:entry.type, label:entry.label, action:action,
                actionValue:plain ? JSON.stringify(action) : undefined,
                childrenValue:plain ? JSON.stringify(items.children) : undefined,
                path:path, index:index, button:button, model:model, entry:entry, items:items}
    } catch (err) { return null }
}

function matches(saved, path, index, button) {
    var now = capture(path, index, button)
    return !!saved && !!now && saved.path === now.path && saved.index === now.index &&
        saved.button === now.button && saved.model === now.model &&
        saved.count === now.count && saved.type === now.type && saved.label === now.label &&
        saved.action === now.action && saved.actionValue === now.actionValue &&
        saved.childrenValue === now.childrenValue &&
        !!saved.entry && saved.entry === now.entry && saved.items === now.items
}
