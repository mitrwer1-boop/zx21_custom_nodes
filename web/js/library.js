import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

function el(tag, text = "", cls = "") {
    const item = document.createElement(tag);
    item.className = cls;
    item.textContent = text;
    return item;
}
function button(label, action, cls) {
    const b = el("button", label, cls);
    b.onclick = action;
    return b;
}
function select(label, values) {
    const s = el("select");
    s.title = label;
    s.add(new Option(label, ""));
    for (const value of values) s.add(new Option(value, value));
    return s;
}
function input(type, hint) {
    const field = el("input");
    field.type = type;
    field.title = field.placeholder = hint;
    return field;
}

function panel(name, hint) {
    const dialog = el("dialog", "", "zx-library");
    const css = el("style");
    css.textContent = `
    dialog.zx-library{margin:auto;width:min(960px,94vw);height:min(690px,86vh);padding:0;
      background:#181b21;color:#eceff4;border:1px solid #414751;border-radius:16px;
      box-shadow:0 30px 100px #0009;font:14px/1.45 system-ui;color-scheme:dark}
    dialog.zx-library[open]{display:flex;flex-direction:column}
    .zx-library::backdrop{background:#07091099}
    .zx-library *{box-sizing:border-box}
    .zx-library :is(header,footer,.bar,.row){display:flex;align-items:center;gap:8px;flex-wrap:wrap}
    .zx-library header{padding:18px 20px 12px;font-weight:600;font-size:19px;justify-content:space-between}
    .zx-library .bar,.zx-library footer{padding:10px 18px;border-block:1px solid #343944}
    .zx-library footer{color:#adb8c8;font-size:12px;min-height:40px}
    .zx-library :is(input,button,select){min-width:0;max-width:100%;font:inherit;font-size:13px;
      padding:7px 11px;color:inherit;background:#282d37;border:1px solid #404755;border-radius:7px}
    .zx-library input[type=search]{flex:1 1 170px;background:#101319}
    .zx-library select{max-width:210px}
    .zx-library button{cursor:pointer}
    .zx-library button:hover,.zx-library .active{background:#304a53;color:#aaf3e7;border-color:#568f8b}
    .zx-library button:disabled{opacity:.5;cursor:default}
    .zx-library .body{display:flex;flex:1;min-height:0;overflow:hidden}
    .zx-library .list{flex:1;overflow:auto;padding:8px}
    .zx-library .row{padding:5px 8px;border-bottom:1px solid #303640;flex-wrap:nowrap}
    .zx-library .row button{background:transparent;border:0;text-align:left;overflow-wrap:anywhere}
    .zx-library .row:hover{background:#232933}
    .zx-library .grow{flex:1;white-space:pre-line}
    .zx-library small{color:#a6bacb}
    .zx-library .star{font-size:18px;color:#ffd278}
    .zx-library article{flex:1.7;overflow:auto;border-left:1px solid #343944;padding:18px}
    .zx-library .bar.inner{padding:10px 0;border:none}
    .zx-library pre{font:14px/1.55 system-ui;white-space:pre-wrap;overflow-wrap:anywhere;
      padding:12px;background:#101319;border-radius:8px;user-select:text;margin:0 0 12px}
    .zx-library .danger{color:#ffaba7}
    @media(max-width:700px){.zx-library .body{flex-direction:column}.zx-library article{flex:2}}
    `;
    const head = el("header", name);
    head.append(button("Close ×", () => dialog.close()));
    const bar = el("div", "", "bar");
    const search = input("search", hint);
    bar.append(search);
    const body = el("div", "", "body");
    const list = el("div", "", "list");
    const status = el("footer", "Loading…");
    body.append(list);
    dialog.append(css, head, bar, body, status);
    dialog.onclose = () => dialog.remove();
    dialog.onkeydown = e => e.stopPropagation();
    document.body.append(dialog);
    dialog.showModal();
    search.focus();
    return { dialog, bar, body, search, list, status };
}

async function request(path, data) {
    const response = await api.fetchApi("/zx21/" + path, data ? {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
    } : { cache: "no-store" });
    if (!response.ok) throw new Error("HTTP " + response.status);
    return response.json();
}

function assign(node, name, value) {
    const w = node.widgets?.find(item => item.name === name);
    if (!w) throw new Error("Widget unavailable");
    app.graph.beforeChange?.();
    try {
        w.value = value;
        if (w.inputEl) w.inputEl.value = value;
        w.callback?.call(w, value, app.canvas, node);
        node.setDirtyCanvas?.(true, true);
    } finally {
        app.graph.afterChange?.();
    }
}

export async function openModels(node, refresh) {
    const { dialog, bar, search, list, status } = panel("Model Selector", "Search models…");
    try {
        const [payload, recent] = await Promise.all([refresh(node), request("recent").catch(() => [])]);
        if (!payload?.models?.length) throw new Error(payload?.error || "No models. Check provider settings.");
        const { models, details, scope } = payload;
        const key = "zx21.favorites." + scope;
        const stars = new Set(JSON.parse(localStorage.getItem(key) || "[]"));
        const providers = [...new Set(models.map(id => details[id].provider).filter(Boolean))].sort();
        const provider = select("All providers", providers);
        const buttons = {};
        let mode = "All";
        for (const label of ["All", "★ Favorites", "Recent", "Vision", "Reasoning"]) {
            buttons[label] = button(label, () => { mode = label; render(); });
            bar.append(buttons[label]);
        }
        bar.append(provider);
        function render(keep = false) {
            const pos = list.scrollTop;
            for (const [label, b] of Object.entries(buttons)) b.classList.toggle("active", label === mode);
            const ids = (mode === "Recent" ? recent : models).filter(id => {
                const d = details[id];
                return Object.hasOwn(details, id) && id.toLowerCase().includes(search.value.trim().toLowerCase())
                    && (!provider.value || provider.value === d.provider)
                    && (mode !== "★ Favorites" || stars.has(id))
                    && (mode !== "Vision" || d.vision) && (mode !== "Reasoning" || d.reasoning);
            });
            list.replaceChildren();
            for (const id of ids) {
                const d = details[id];
                const selected = node.widgets.find(w => w.name === "model")?.value === id;
                const row = el("div", "", selected ? "row active" : "row");
                row.append(button(stars.has(id) ? "★" : "☆", () => {
                    if (stars.has(id)) stars.delete(id); else stars.add(id);
                    localStorage.setItem(key, JSON.stringify([...stars]));
                    render(true);
                }, "star"), button(id, () => {
                    assign(node, "model", id);
                    dialog.close();
                }, "grow"), el("small", [d.vision && "Vision", d.reasoning && "Reasoning",
                    d.context && d.context.toLocaleString() + " ctx"].filter(Boolean).join(" · ")));
                list.append(row);
            }
            list.scrollTop = keep ? pos : 0;
            status.textContent = ids.length + " / " + models.length +
                (payload.stale ? " · Offline cache" : " · Capabilities depend on provider metadata");
        }
        provider.onchange = search.oninput = () => render();
        render();
    } catch (error) { status.textContent = error.message; }
}

function download(item, format) {
    const text = format === "json" ? JSON.stringify(item, null, 2)
        : [item.timestamp, item.model, "", "Prompt", item.prompt, "", "Response", item.response].join("\n");
    const link = el("a");
    link.href = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
    link.download = "zx21-" + item.id + "." + format;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

export function openHistory(node, refresh) {
    const { dialog, bar, body, search, list, status } = panel("Prompt History", "Search prompts and responses…");
    let model = select("All models", []);
    const from = input("date", "From"), to = input("date", "Through");
    const star = button("★ Favorites", () => {
        star.classList.toggle("active");
        load();
    });
    bar.append(model, el("small", "From"), from, el("small", "To"), to, star);
    const article = el("article");
    body.append(article);
    let version = 0, selection = 0, timer;
    const fail = error => { status.textContent = error.message; };
    async function load(prefer) {
        const seq = ++version;
        try {
            const query = new URLSearchParams({ q: search.value.trim(), model: model.value,
                from: from.value, to: to.value, star: star.classList.contains("active") ? "1" : "" });
            const result = await request("library?" + query);
            if (seq !== version || !dialog.open) return;
            const replace = select("All models", result.models);
            if (result.models.includes(model.value)) replace.value = model.value;
            replace.onchange = () => load();
            model.replaceWith(replace);
            model = replace;
            status.textContent = result.items.length + " entries · Newest first";
            const pos = list.scrollTop;
            list.replaceChildren();
            article.replaceChildren();
            selection++;
            for (const item of result.items) {
                const row = el("div", "", "row");
                const label = (item.favorite ? "★ " : "") + item.timestamp + "\n" +
                    (item.preview.replace(/\s+/g, " ").slice(0, 65) || "(image only)");
                row.append(button(label, () => show(item.id, row), "grow"));
                row.dataset.id = item.id;
                list.append(row);
            }
            const current = list.querySelector('[data-id="' + prefer + '"]') || list.firstChild;
            if (current) show(Number(current.dataset.id), current);
            else article.textContent = "No matching entries.";
            list.scrollTop = prefer ? pos : 0;
        } catch (error) { fail(error); }
    }
    async function show(id, row) {
        const seq = ++selection;
        list.querySelector(".active")?.classList.remove("active");
        row.classList.add("active");
        article.textContent = "Loading…";
        try {
            const { item } = await request("library?id=" + id);
            if (seq !== selection || !dialog.open) return;
            if (!item) return load();
            const actions = el("div", "", "bar inner");
            async function edit(action) {
                if (action === "delete" && !confirm("Delete this history entry?")) return;
                try {
                    await request("library", { id, action, value: !item.favorite });
                    refresh();
                    load(id);
                } catch (error) { fail(error); }
            }
            actions.append(button(item.favorite ? "★ Saved" : "☆ Favorite", () => edit("favorite")),
                button("TXT", () => download(item, "txt")), button("JSON", () => download(item, "json")),
                button("Delete", () => edit("delete"), "danger"));
            const summary = [item.timestamp, item.seconds != null && item.seconds + " s",
                item.input_tokens != null && item.input_tokens + " in",
                item.output_tokens != null && item.output_tokens + " out",
                item.reasoning_tokens != null && item.reasoning_tokens + " reasoning"].filter(Boolean);
            article.replaceChildren(el("strong", item.model || "Imported entry"), el("br"),
                el("small", summary.join(" · ")), actions);
            const targets = (app.graph?._nodes ?? []).filter(n =>
                (n.comfyClass || n.type) === "OpenAICompatibleLoader" &&
                n.widgets?.some(w => w.name === "prompt") &&
                !n.inputs?.some(i => i.name === "prompt" && i.link != null));
            const target = select("Choose adapter", []);
            for (const n of targets) target.add(new Option("#" + n.id + " " + n.title, String(n.id)));
            if (targets.includes(node)) target.value = String(node.id);
            else if (targets.length === 1) target.selectedIndex = 1;
            const restore = button("Restore prompt", () => {
                const dest = targets.find(n => String(n.id) === target.value);
                if (!dest || !app.graph._nodes.includes(dest)) return;
                const old = dest.widgets.find(w => w.name === "prompt").value;
                if (old && old !== item.prompt && !confirm("Replace the current prompt in #" + dest.id + "?")) return;
                assign(dest, "prompt", item.prompt);
                dialog.close();
            });
            restore.disabled = !target.value;
            target.onchange = () => { restore.disabled = !target.value; };
            const group = el("div", "", "bar inner");
            group.append(target, restore);
            article.append(group);
            for (const key of ["prompt", "response"]) {
                const title = el("div", key.toUpperCase(), "bar inner");
                const block = el("pre", item[key]);
                title.append(button("Copy", async () => {
                    try {
                        await navigator.clipboard.writeText(item[key]);
                        status.textContent = "Copied " + key;
                    } catch {
                        window.getSelection().selectAllChildren(block);
                        status.textContent = "Press Ctrl+C to copy the selection";
                    }
                }));
                article.append(title, block);
            }
            article.scrollTop = 0;
        } catch (error) { fail(error); }
    }
    search.oninput = () => {
        clearTimeout(timer);
        timer = setTimeout(() => load(), 180);
    };
    from.onchange = to.onchange = () => load();
    load();
}
