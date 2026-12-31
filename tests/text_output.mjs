import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const source = readFileSync(new URL("../web/js/text_output.js", import.meta.url), "utf8");
const requests = [];
const timers = [];
let extension, tick;
class Output {
    type = "ZX21TextOutput";
    widgets = [{ name: "text_preview" }];
    constructor(id) { this.id = id; }
}
const nodes = Array.from({ length: 20 }, (_, i) => new Output(i));
const graph = { id: "wf", _nodes: nodes };
const events = { addEventListener(name, fn) { this[name] = fn; } };
vm.runInNewContext(source.replace(/^import .*$/gm, ""), {
    app: { graph, registerExtension(ext) { extension = ext; } },
    document: events, window: events, api: events, console, performance,
    setInterval(fn, ms) { assert.equal(ms, 5000); tick = fn; },
    setTimeout(fn, ms) { const cb = () => fn(); cb.delay = ms; timers.push(cb); return cb; },
    clearTimeout(fn) {
        const index = timers.indexOf(fn);
        if (index >= 0) timers.splice(index, 1);
    },
    fetch(url, options) {
        assert.equal(url, "/zx21/outputs");
        return new Promise(resolve => requests.push({
            payload: JSON.parse(options.body),
            reply(outputs) { resolve({ ok: true, json: async () => ({ outputs }) }); },
        }));
    },
});
await extension.beforeRegisterNodeDef(Output, { name: "ZX21TextOutput" });
await extension.afterConfigureGraph();
tick();
assert.equal(timers.length, 1);
timers.shift()();
assert.equal(requests.length, 1);
assert.equal(Object.keys(requests[0].payload.nodes).length, 20);
nodes[0].onExecuted({ text: ["live"] });
requests[0].reply({ 0: { text: "old", revision: 1 }, 1: { text: "saved", revision: 2 } });
await new Promise(setImmediate);
assert.equal(nodes[0].widgets[0].value, "live");
assert.equal(nodes[1].widgets[0].value, "saved");
tick();
timers.shift()();
assert.equal(requests[1].payload.nodes[1], 2);
graph.id = "other";
requests[1].reply({ 1: { text: "foreign", revision: 3 } });
await new Promise(setImmediate);
assert.equal(nodes[1].widgets[0].value, "saved");
console.log("Text Output batching, revisions and stale replies passed");

graph.id = "wf";
events.visibilitychange();
events.focus();
assert.equal(requests.length, 3);
assert.equal(Object.keys(requests[2].payload.nodes).length, 20);
assert.deepEqual(timers.map(t => t.delay), [300, 1000, 3000]);
timers.shift()();
assert.equal(requests.length, 4);
requests[2].reply({ 1: { text: "early", revision: 4 } });
await new Promise(setImmediate);
assert.equal(nodes[1].widgets[0].value, "early");
timers.shift()();
requests[4].reply({ 1: { text: "latest", revision: 6 } });
await new Promise(setImmediate);
requests[3].reply({ 1: { text: "late", revision: 5 } });
await new Promise(setImmediate);
assert.equal(nodes[1].widgets[0].value, "latest");
timers.shift()();
assert.equal(requests.length, 6);
events.reconnected();
assert.equal(requests.length, 7);
events.hidden = true;
events.visibilitychange();
tick();
assert.equal(timers.length, 0);
events.hidden = false;
events.visibilitychange();
assert.equal(requests.length, 8);
events.hidden = true;
events.visibilitychange();
assert.equal(timers.length, 0);
console.log("Immediate wake, retry schedule, overlapping replies and hidden tab passed");
