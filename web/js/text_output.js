import { app } from "../../../scripts/app.js";
import { ComfyWidgets } from "../../../scripts/widgets.js";
import { api } from "../../../scripts/api.js";

console.log("[zx21] text output extension loaded");

const TAG = "[zx21]";
const NODE_TYPE = "ZX21TextOutput";
const WIDGET_NAME = "text_preview";
// Local endpoint; cheap, and makes the display self-healing even if the
// WebSocket `executed` event was lost while the tab was hidden/asleep.
const SYNC_INTERVAL_MS = 5000;

function isTextOutput(node) {
    return node?.type === NODE_TYPE || node?.comfyClass === NODE_TYPE;
}

function getWidget(node) {
    return node?.widgets?.find((w) => w.name === WIDGET_NAME);
}

function ensureWidget(node) {
    if (!isTextOutput(node)) return null;
    let widget = getWidget(node);
    if (widget) return widget;

    try {
        widget = ComfyWidgets.STRING(
            node,
            WIDGET_NAME,
            ["STRING", { multiline: true }],
            app,
        ).widget;
    } catch (err) {
        console.warn(`${TAG} text output: widget creation failed`, err);
        return null;
    }

    widget.inputEl.readOnly = true;
    widget.serialize = false; // never persist output text into the workflow
    widget.inputEl.style.opacity = "0.85";

    try {
        node.setSize([
            Math.max(node.size[0], 460),
            Math.max(node.size[1], 240),
        ]);
    } catch { /* setSize is optional on some node shims */ }

    if (typeof node._zx21_text === "string") {
        widget.value = node._zx21_text;
        if (widget.inputEl) widget.inputEl.value = node._zx21_text;
    }
    return widget;
}

function setText(node, value) {
    if (typeof value !== "string") return;
    node._zx21_text = value;
    const widget = ensureWidget(node);
    if (!widget) return;

    if (widget.value !== value) widget.value = value;
    if (widget.inputEl && widget.inputEl.value !== value) {
        widget.inputEl.value = value;
    }
    node.setDirtyCanvas?.(true, false);
    app.graph?.setDirtyCanvas?.(true, false);
}

// Monotonic per-node sequence: a slow response must never overwrite a newer
// live `executed` value or a newer applied result.
function bumpSeq(node) {
    node._zx21_seq = (node._zx21_seq ?? 0) + 1;
    return node._zx21_seq;
}

function currentWorkflowId() {
    try {
        const id = String(app.graph?.id ?? app.graph?.serialize?.().id ?? "");
        // Headless/unsaved workflows without a real id have no durable scope.
        if (!id || id === "00000000-0000-0000-0000-000000000000") return "";
        return id;
    } catch {
        return "";
    }
}

// Coalesce graph setup, focus and reconnect events in the same frame.
const pending = new Set();
let scheduled = null;

function syncNode(node) {
    if (!isTextOutput(node) || node.id == null) return;
    pending.add(node);
    if (scheduled === null) scheduled = setTimeout(flushPending, 30);
}

function flushPending() {
    if (scheduled !== null) clearTimeout(scheduled);
    scheduled = null;
    if (!pending.size) return;
    const workflowId = currentWorkflowId();
    const active = new Set(app.graph?._nodes ?? []);
    const nodes = [...pending].filter(n => active.has(n));
    pending.clear();
    if (!workflowId) return;
    for (let i = 0; i < nodes.length; i += 256) {
        syncBatch(workflowId, nodes.slice(i, i + 256));
    }
}

async function syncBatch(workflowId, nodes) {
    const targets = nodes.map(node => ({
        node, id: String(node.id), seq: bumpSeq(node),
    }));
    const revisions = Object.fromEntries(targets.map(({ node, id }) =>
        [id, node._zx21_revision ?? null]));
    try {
        const res = await fetch("/zx21/outputs", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ workflow_id: workflowId, nodes: revisions }),
            cache: "no-store",
        });
        if (!res.ok) return;
        const { outputs } = await res.json();
        if (workflowId !== currentWorkflowId()) return;
        for (const { node, id, seq } of targets) {
            // A retry still in flight must not suppress a useful earlier reply.
            if (seq <= (node._zx21_applied ?? 0) || String(node.id) !== id) continue;
            const entry = outputs?.[id];
            if (typeof entry?.text !== "string") continue;
            node._zx21_applied = seq;
            node._zx21_revision = entry.revision;
            setText(node, entry.text);
        }
    } catch {
        // The next visible tick retries after a disconnect.
    }
}

function syncAll() {
    for (const node of app.graph?._nodes ?? []) syncNode(node);
}

let retries = [];
let lastWake = -Infinity;

function cancelRetries() {
    for (const timer of retries) clearTimeout(timer);
    retries = [];
}

function syncNow() {
    if (document.hidden) return;
    syncAll();
    flushPending();
}

function wake() {
    if (document.hidden) return;
    const now = performance.now();
    // Focus and visibilitychange often arrive together.
    if (now - lastWake < 100) return;
    lastWake = now;
    cancelRetries();
    syncNow();
    retries = [300, 1000, 3000].map(ms => setTimeout(syncNow, ms));
}

document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
        lastWake = -Infinity;
        cancelRetries();
    } else wake();
});
window.addEventListener("focus", wake);
window.addEventListener("pageshow", wake);
try {
    api.addEventListener("reconnected", syncNow);
} catch (err) {
    console.warn(`${TAG} text output: could not hook socket reconnect`, err);
}
// Periodic fallback only while the tab is visible; returning to the tab
// triggers an immediate sync above.  Unchanged text is not retransmitted
// because matching revisions are omitted from the response.
setInterval(() => {
    if (!document.hidden) syncAll();
}, SYNC_INTERVAL_MS);

app.registerExtension({
    name: "zx21.textOutput",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            ensureWidget(this);
            return result;
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            this._zx21_applied = bumpSeq(this);
            const text = Array.isArray(message?.text)
                ? message.text[0]
                : message?.text;
            setText(this, text);
        };

        const originalDraw = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (ctx) {
            originalDraw?.apply(this, arguments);
            if (!getWidget(this)) ensureWidget(this);
        };

        const originalMenu = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (_, options) {
            const result = originalMenu?.apply(this, arguments);
            options.push({
                content: "🔄 Sync last output",
                callback: () => { this._zx21_revision = null; syncNode(this); },
            });
            return result;
        };
    },

    async nodeCreated(node) {
        if (!isTextOutput(node)) return;
        ensureWidget(node);
        node._zx21Sync = () => syncNode(node);
        node._zx21_revision = null;
        // afterConfigureGraph re-syncs with the restored node ids; this
        // covers nodes dropped in manually.
        setTimeout(() => syncNode(node), 0);
    },

    async afterConfigureGraph() {
        for (const node of app.graph?._nodes ?? []) {
            if (!isTextOutput(node)) continue;
            ensureWidget(node);
            node._zx21Sync = () => syncNode(node);
            node._zx21_revision = null;
            syncNode(node);
        }
    },
});
