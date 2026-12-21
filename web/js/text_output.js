import { app } from "../../../scripts/app.js";
import { ComfyWidgets } from "../../../scripts/widgets.js";
import { api } from "../../../scripts/api.js";

console.log("[zx21] text output extension loaded");

const TAG = "[zx21]";
const NODE_TYPE = "ZX21TextOutput";
const WIDGET_NAME = "text_preview";
// Local endpoint; cheap, and makes the display self-healing even if the
// WebSocket `executed` event was lost while the tab was hidden/asleep.
const SYNC_INTERVAL_MS = 4000;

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
// live `executed` value (or a newer sync request).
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

async function syncNode(node) {
    if (!isTextOutput(node)) return;
    const nodeId = node.id;
    if (nodeId === undefined || nodeId === null) return;
    const workflowId = currentWorkflowId();
    if (!workflowId) return; // no durable scope (e.g. headless API prompt)

    const seq = bumpSeq(node);
    // Revision is monotonic on the server (wall clock can repeat/rewind).
    const revision = Number.isFinite(node._zx21_revision)
        ? node._zx21_revision
        : null;
    const sinceParam = revision === null
        ? ""
        : `&since_rev=${encodeURIComponent(String(revision))}`;
    try {
        const res = await fetch(
            `/zx21/output?node_id=${encodeURIComponent(String(nodeId))}` +
            `&workflow_id=${encodeURIComponent(workflowId)}` +
            sinceParam,
            { cache: "no-store" },
        );
        if (!res.ok) return;
        const data = await res.json();
        if (node._zx21_seq !== seq) return; // superseded meanwhile
        if (data?.unchanged) {
            if (typeof data.revision === "number") {
                node._zx21_revision = data.revision;
            }
            return;
        }
        if (typeof data?.text === "string") {
            if (typeof data.revision === "number") {
                node._zx21_revision = data.revision;
            }
            setText(node, data.text);
        }
    } catch (err) {
        // Local server unavailable momentarily; the next tick retries.
    }
}

function syncAll() {
    try {
        for (const node of app.graph?._nodes ?? []) {
            if (isTextOutput(node)) syncNode(node);
        }
    } catch { /* graph not ready yet */ }
}

// ── Self-healing triggers ─────────────────────────────────────────────
document.addEventListener("visibilitychange", () => {
    if (!document.hidden) syncAll();
});
window.addEventListener("focus", syncAll);
window.addEventListener("pageshow", syncAll);
try {
    api.addEventListener("reconnected", syncAll);
} catch (err) {
    console.warn(`${TAG} text output: could not hook socket reconnect`, err);
}
// Periodic fallback only while the tab is visible; returning to the tab
// triggers an immediate sync above.  Unchanged text is not retransmitted
// (`since` + the tiny `unchanged` answer).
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
            bumpSeq(this);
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
                callback: () => syncNode(this),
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
