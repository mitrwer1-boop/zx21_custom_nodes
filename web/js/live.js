import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

// A transient panel keeps the saved node size and widget positions intact.
let active = null;
function closePanel() {
    if (!active) return;
    clearInterval(active.timer);
    clearTimeout(active.dismiss);
    active.panel.remove();
    active = null;
}

function createPanel(info) {
    closePanel();
    const panel = document.createElement("section");
    panel.style.cssText = `
        position:fixed; right:24px; bottom:48px; z-index:1000;
        width:min(430px,85vw); padding:14px; border-radius:12px;
        background:var(--comfy-menu-bg,#23252b); color:var(--input-text,#eee);
        box-shadow:0 6px 32px #0006; border:1px solid #8886;
        font:13px/1.5 system-ui; max-height:60vh; overflow:auto`;
    const header = document.createElement("div");
    header.style.cssText = "display:flex;align-items:center;justify-content:space-between";
    const title = document.createElement("strong");
    const stop = document.createElement("button");
    stop.textContent = "■ Stop";
    stop.title = "Interrupt this ComfyUI prompt";
    stop.style.cssText = "border:0;border-radius:6px;background:#a73842;color:white;padding:6px 14px;cursor:pointer";
    stop.hidden = !info.prompt_id;
    stop.onclick = async () => {
        if (!info.prompt_id) return;
        stop.disabled = true;
        stop.textContent = "Stopping…";
        try {
            const response = await api.fetchApi("/interrupt", {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ prompt_id: info.prompt_id }),
            });
            if (!response.ok) throw new Error("Interrupt failed");
        } catch {
            stop.disabled = false;
            stop.textContent = "Retry stop";
        }
    };
    header.append(title, stop);
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Reasoning";
    details.hidden = true;
    const thought = document.createElement("div");
    const answer = document.createElement("div");
    for (const box of [thought, answer]) {
        box.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere;overflow:auto;max-height:22vh;margin-top:8px";
    }
    details.append(summary, thought);
    panel.append(header, details, answer);
    document.body.append(panel);
    const start = performance.now() - info.elapsed * 1000;
    function update() {
        const state = answer.textContent ? "Generating" : thought.textContent ? "Thinking" : "Waiting";
        title.textContent = `zx21 #${info.node} · ${state} · ${((performance.now() - start) / 1000).toFixed(1)}s`;
    }
    update();
    active = { ...info, panel, details, thought, answer, title, stop, timer: setInterval(update, 250) };
}

function append(box, text) {
    if (!text) return;
    const follow = box.scrollHeight - box.scrollTop - box.clientHeight < 32;
    // Bound long previews. The Python outputs always receive the full result.
    box.textContent = (box.textContent + text).slice(-12000);
    if (follow) box.scrollTop = box.scrollHeight;
}

api.addEventListener("zx21.progress", ({ detail: info }) => {
    if (info.workflow_id && app.graph?.id && info.workflow_id !== String(app.graph.id)) return;
    if (info.state === "start") createPanel(info);
    if (!active || active.prompt_id !== info.prompt_id || active.node !== info.node) return;
    if (info.state === "delta" || info.state === "done") {
        if (info.reasoning) active.details.hidden = false;
        append(active.thought, info.reasoning);
        append(active.answer, info.text);
        if (info.state === "done") {
            clearInterval(active.timer);
            active.title.textContent = info.stats || "Done";
            active.stop.hidden = false;
            active.stop.disabled = false;
            active.stop.title = "Close";
            active.stop.textContent = "×";
            active.stop.onclick = closePanel;
            active.dismiss = setTimeout(closePanel, 5000);
        }
    } else if (info.state !== "start") {
        closePanel();
    }
});
for (const event of ["execution_interrupted", "execution_error", "execution_success"]) {
    api.addEventListener(event, ({ detail }) => {
        if (active && !active.dismiss && detail?.prompt_id === active.prompt_id) closePanel();
    });
}
api.addEventListener("reconnecting", closePanel);
app.registerExtension({ name: "zx21.live", beforeConfigureGraph: closePanel });
