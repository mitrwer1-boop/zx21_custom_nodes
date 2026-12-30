import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const events = {};
const requests = [];
let panel, dismiss;
function element() {
    return {
        style: {}, children: [], textContent: "",
        append(...items) { this.children.push(...items); },
        remove() { panel = null; },
    };
}
const api = {
    addEventListener(name, fn) { events[name] = fn; },
    async fetchApi(path, request) {
        requests.push([path, JSON.parse(request.body).prompt_id]);
        return { ok: true };
    },
};
const source = readFileSync(new URL("../web/js/live.js", import.meta.url), "utf8");
vm.runInNewContext(source.replace(/^import .*$/gm, ""), {
    app: { graph: { id: "wf" }, registerExtension() {} }, api,
    document: { createElement: element, body: { append(el) { panel = el; } } },
    performance, setInterval() {}, clearInterval() {}, clearTimeout() {},
    setTimeout(fn) { dismiss = fn; return 1; },
});
function send(state, extra = {}) {
    events["zx21.progress"]({ detail: {
        node: "7", workflow_id: "wf", prompt_id: "p", state, elapsed: 0, ...extra,
    } });
}
send("start", { workflow_id: "other" });
assert.equal(panel, undefined);
send("start");
send("delta", { text: "hi", reasoning: "thought" });
assert.equal(panel.children[1].hidden, false);
assert.equal(panel.children[2].textContent, "hi");
await panel.children[0].children[1].onclick();
assert.deepEqual(requests, [["/interrupt", "p"]]);
send("cancelled");
assert.equal(panel, null);
send("start");
send("delta", { text: "a" });
send("done", { text: "b", stats: "Total 2s" });
assert.equal(panel.children[2].textContent, "ab");
assert.equal(panel.children[0].children[0].textContent, "Total 2s");
dismiss();
assert.equal(panel, null);
console.log("Live preview, targeted stop and final statistics passed");
