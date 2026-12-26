/** Undo/Redo history stack + A/B Grade Slots for FilmLab Studio 2.0. */

function cloneSnapshot(snap) {
    return {
        params: { ...(snap?.params || {}) },
        matchStockGrain: Boolean(snap?.matchStockGrain),
    };
}

function serializeSnapshot(snap) {
    const keys = Object.keys(snap?.params || {}).sort();
    const norm = {};
    for (const k of keys) norm[k] = snap.params[k];
    return JSON.stringify({ p: norm, m: Boolean(snap?.matchStockGrain) });
}

export function createStudioHistoryController({
    captureSnapshot,
    applySnapshot,
    maxEntries = 50,
    onUpdate = null,
}) {
    const initial = cloneSnapshot(captureSnapshot());
    const slotState = {
        A: { current: cloneSnapshot(initial), currentKey: serializeSnapshot(initial), past: [], future: [] },
        B: { current: cloneSnapshot(initial), currentKey: serializeSnapshot(initial), past: [], future: [] },
    };
    let activeSlot = "A";
    let txStart = null;

    const active = () => slotState[activeSlot];

    function notify() {
        const s = active();
        onUpdate?.({
            canUndo: s.past.length > 0,
            canRedo: s.future.length > 0,
            activeSlot,
            pastCount: s.past.length,
            futureCount: s.future.length,
        });
    }

    function pushState(nextSnap) {
        const s = active();
        const next = cloneSnapshot(nextSnap);
        const nextKey = serializeSnapshot(next);
        if (nextKey === s.currentKey) return false;
        s.past.push(s.current);
        if (s.past.length > maxEntries) s.past.shift();
        s.future.length = 0;
        s.current = next;
        s.currentKey = nextKey;
        notify();
        return true;
    }

    function record() {
        if (txStart !== null) return false;
        return pushState(captureSnapshot());
    }

    function beginTransaction() {
        if (txStart === null) {
            txStart = cloneSnapshot(active().current);
        }
    }

    function commitTransaction() {
        if (txStart === null) return false;
        const s = active();
        const startSnap = txStart;
        const startKey = serializeSnapshot(startSnap);
        txStart = null;
        const liveSnap = cloneSnapshot(captureSnapshot());
        const liveKey = serializeSnapshot(liveSnap);
        if (liveKey === startKey) return false;
        s.past.push(startSnap);
        if (s.past.length > maxEntries) s.past.shift();
        s.future.length = 0;
        s.current = liveSnap;
        s.currentKey = liveKey;
        notify();
        return true;
    }

    function cancelTransaction() {
        txStart = null;
    }

    function undo() {
        txStart = null;
        const s = active();
        if (s.past.length === 0) return false;
        s.future.push(s.current);
        s.current = s.past.pop();
        s.currentKey = serializeSnapshot(s.current);
        applySnapshot(cloneSnapshot(s.current));
        notify();
        return true;
    }

    function redo() {
        txStart = null;
        const s = active();
        if (s.future.length === 0) return false;
        s.past.push(s.current);
        s.current = s.future.pop();
        s.currentKey = serializeSnapshot(s.current);
        applySnapshot(cloneSnapshot(s.current));
        notify();
        return true;
    }

    function switchSlot(targetSlot) {
        const nextSlot = targetSlot === "B" ? "B" : "A";
        if (nextSlot === activeSlot) return false;
        txStart = null;
        const live = cloneSnapshot(captureSnapshot());
        const prev = active();
        prev.current = live;
        prev.currentKey = serializeSnapshot(live);
        activeSlot = nextSlot;
        const next = active();
        applySnapshot(cloneSnapshot(next.current));
        notify();
        return true;
    }

    function copyActiveToOther() {
        const live = cloneSnapshot(captureSnapshot());
        const liveKey = serializeSnapshot(live);
        const cur = active();
        cur.current = cloneSnapshot(live);
        cur.currentKey = liveKey;
        const other = activeSlot === "A" ? "B" : "A";
        slotState[other] = { current: cloneSnapshot(live), currentKey: liveKey, past: [], future: [] };
        notify();
        return other;
    }

    function syncExternal() {
        if (txStart !== null) return;
        pushState(captureSnapshot());
    }

    function canUndo() {
        return active().past.length > 0;
    }

    function canRedo() {
        return active().future.length > 0;
    }

    function getActiveSlot() {
        return activeSlot;
    }

    notify();
    return {
        record,
        beginTransaction,
        commitTransaction,
        cancelTransaction,
        undo,
        redo,
        switchSlot,
        copyActiveToOther,
        syncExternal,
        canUndo,
        canRedo,
        getActiveSlot,
    };
}
