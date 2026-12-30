"""Standalone sanity tests for zx21_custom_nodes (no ComfyUI required).

Run from the repository root:  python tests/test_nodes.py
Image tests are skipped when numpy/Pillow are not installed.
"""
from unittest.mock import patch
import base64
import io
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nodes.api_client import _normalize_url, _parse_retry_after
from nodes.openai_compatible import OpenAICompatibleLoader as Loader
from nodes.prompt_history import PromptHistoryViewer
import nodes.text_output as text_output

CHECKS = 0


def check(name, condition, detail=""):
    global CHECKS
    assert condition, f"FAIL {name} {detail}"
    CHECKS += 1
    print(f"ok  {name}")


def test_reasoning_extraction():
    got = Loader._extract_reasoning(
        "OK", {"choices": [{"message": {"content": "OK", "reasoning": "step one"}}]}
    )
    check("nanoGPT message.reasoning", got == ("OK", "step one"))

    got = Loader._extract_reasoning(
        "OK", {"choices": [{"message": {"content": "OK", "reasoning_content": "legacy"}}]}
    )
    check("legacy reasoning_content", got == ("OK", "legacy"))

    got = Loader._extract_reasoning(
        "OK",
        {"choices": [{"message": {"content": "OK", "reasoning_details": [
            {"type": "reasoning.text", "text": "a"},
            {"type": "reasoning.text", "text": "b"}]}}]},
    )
    check("reasoning_details joined", got == ("OK", "a\n\nb"))

    got = Loader._extract_reasoning(
        "<think>hidden</think>Visible",
        {"choices": [{"message": {"content": "<think>hidden</think>Visible"}}]},
    )
    check("think tags stripped", got == ("Visible", "hidden"))

    got = Loader._extract_reasoning(
        "<think>partial", {"choices": [{"message": {"content": "<think>partial"}}]}
    )
    check("unclosed think kept out of response", got == ("", "partial"))

    got = Loader._extract_reasoning(
        None, {"choices": [{"message": {"content": None, "reasoning": "only thinking"}}]}
    )
    check("null content", got == ("", "only thinking"))

    got = Loader._extract_reasoning(
        "<think>tag</think>Answer",
        {"choices": [{"message": {"content": "<think>tag</think>Answer", "reasoning": "field"}}]},
    )
    check("api field wins over tags", got == ("Answer", "field"))


def test_history_clamp():
    select = PromptHistoryViewer._select_entry
    check("newest first", select([{"i": 0}, {"i": 1}, {"i": 2}], 0)["i"] == 2)
    check("second entry", select([{"i": 0}, {"i": 1}, {"i": 2}], 1)["i"] == 1)
    check("oldest of three", select([{"i": 0}, {"i": 1}, {"i": 2}], 4)["i"] == 0)
    check("oldest of two (was IndexError)", select([{"i": 0}, {"i": 1}], 4)["i"] == 0)
    check("single entry", select([{"i": 7}], 4)["i"] == 7)


def test_memory_key():
    loader = Loader()
    loader._MEMORY_STORE.clear()
    k1 = loader._memory_key("n1", "https://a/v1", "model-a", "sys", "key-1")
    k2 = loader._memory_key("n1", "https://a/v1", "model-b", "sys", "key-1")
    k3 = loader._memory_key("n1", "https://a/v1", "model-a", "sys", "key-2")
    check("model switch isolates context", k1 != k2)
    check("account switch isolates context", k1 != k3 and k2 != k3)
    check("raw api key never stored in the key",
          "key-1" not in str(k1) and "key-2" not in str(k3))
    loader._remember_turn(k1, "hi", "hello")
    loader._remember_turn(k2, "other", "context")
    check("memory stored", len(loader._get_history(k1)) == 2)
    check("model switch sees no foreign context",
          all(m["content"] != "hi" for m in loader._get_history(k2)))
    loader._clear_memory("n1")
    check("clear drops every config of the node", loader._MEMORY_STORE == {})
    check("empty key returns no history", loader._get_history(None) == [])


def test_url_and_retry():
    check("normalize appends path",
          _normalize_url("http://h/v1") == "http://h/v1/chat/completions")
    check("normalize keeps full path",
          _normalize_url("http://h/v1/chat/completions") == "http://h/v1/chat/completions")

    check("retry numeric", _parse_retry_after({"Retry-After": "7"}) == 7.0)
    check("retry zero (retry now)", _parse_retry_after({"Retry-After": "0"}) == 0.0)
    check("retry absent", _parse_retry_after({}) is None)
    check("retry garbage", _parse_retry_after({"Retry-After": "soon"}) is None)
    check("retry negative rejected", _parse_retry_after({"Retry-After": "-5"}) is None)
    check("retry NaN rejected", _parse_retry_after({"Retry-After": "nan"}) is None)
    check("retry Infinity rejected", _parse_retry_after({"Retry-After": "inf"}) is None)
    when = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    delay = _parse_retry_after({"Retry-After": when})
    check("retry http-date", delay is not None and 0 <= delay <= 35, f"delay={delay}")


def test_content_building():
    check("text only", Loader._build_user_content("hi", []) == "hi")
    content = Loader._build_user_content("hi", ["data:x", "data:y"])
    check("multimodal order",
          [p["type"] for p in content] == ["image_url", "image_url", "text"]
          and content[-1]["text"] == "hi")
    check("image only", all(p["type"] == "image_url"
                            for p in Loader._build_user_content("", ["data:x"])))


def test_image_encoding():
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        print("skip image encoding (numpy/Pillow not installed)")
        return

    frame = np.zeros((1, 64, 64, 3), dtype=np.float32)
    frame[0, :, :, 0] = 0.86
    urls = Loader._encode_images(frame)
    check("single data url",
          len(urls) == 1 and urls[0].startswith("data:image/jpeg;base64,"))
    image = Image.open(io.BytesIO(base64.b64decode(urls[0].split(",", 1)[1])))
    check("decoded size/mode", image.size == (64, 64) and image.mode == "RGB")

    big = np.zeros((1, 1000, 2000, 3), dtype=np.float32)
    urls = Loader._encode_images(big)
    size = Image.open(io.BytesIO(base64.b64decode(urls[0].split(",", 1)[1]))).size
    check("long side downscaled to 1024", max(size) == 1024, f"size={size}")


def test_http_routes():
    """Offline test of the aiohttp handlers with stubbed ComfyUI server bits."""
    import asyncio
    import importlib.util
    import types

    routes = {}

    class _Routes:
        def get(self, path):
            def deco(fn):
                routes[("GET", path)] = fn
                return fn
            return deco

        def post(self, path):
            def deco(fn):
                routes[("POST", path)] = fn
                return fn
            return deco

    server_stub = types.ModuleType("server")
    server_stub.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=_Routes()))
    aiohttp_stub = types.ModuleType("aiohttp")

    class _Resp:
        def __init__(self, payload):
            self.payload = payload

    aiohttp_stub.web = types.SimpleNamespace(
        json_response=lambda payload, **kw: _Resp(payload))
    sys.modules["server"] = server_stub
    sys.modules["aiohttp"] = aiohttp_stub

    spec = importlib.util.spec_from_file_location(
        "zx21_custom_nodes", ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["zx21_custom_nodes"] = pkg
    spec.loader.exec_module(pkg)

    expected = {("GET", "/zx21/history"), ("GET", "/zx21/output"),
                ("POST", "/zx21/models"), ("POST", "/zx21/outputs")}
    if (ROOT / "legacy").is_dir():  # optional local-only subpackage
        expected.add(("GET", "/zx21/legacy/history"))
    check("routes registered", set(routes) == expected, f"got {sorted(routes)}")

    async def _body(payload):
        return payload

    async def _call(path, payload):
        request = types.SimpleNamespace(json=lambda: _body(payload))
        response = await routes[("POST", path)](request)
        return response.payload

    # happy path + cache (fetch_models is stubbed: no network in tests)
    pkg.LLMModelSelector.fetch_models = staticmethod(
        lambda base_url, api_key: ["model-a", "model-b"])
    first = asyncio.run(_call("/zx21/models",
                              {"base_url": "https://fake/v1", "api_key": "k"}))
    check("models endpoint returns list", first["models"] == ["model-a", "model-b"])
    second = asyncio.run(_call("/zx21/models",
                               {"base_url": "https://fake/v1", "api_key": "k"}))
    check("models endpoint cached", second.get("cached") is True)

    # error paths
    def _boom(base_url, api_key):
        raise RuntimeError("boom")

    pkg.LLMModelSelector.fetch_models = staticmethod(_boom)
    failed = asyncio.run(_call("/zx21/models",
                               {"base_url": "https://fake2/v1", "force": True}))
    check("models endpoint error path",
          failed["models"] == [] and "boom" in failed["error"])
    empty = asyncio.run(_call("/zx21/models", {}))
    check("empty base_url rejected", empty["error"] == "base_url is empty")

    history = asyncio.run(routes[("GET", "/zx21/history")](None))
    check("history endpoint returns list", isinstance(history.payload, list))

    # durable text output endpoint (workflow-scoped store)
    pkg_text = sys.modules["zx21_custom_nodes.nodes.text_output"]
    pkg_text._LAST_OUTPUTS.clear()
    old_store = pkg_text.STORE_FILE
    with tempfile.TemporaryDirectory() as tmp:
        pkg_text.STORE_FILE = Path(tmp) / "outputs.json"
        try:
            pkg_text.record_output("7", "hello", workflow_id="wf-1")

            async def _get_output(node_id, workflow_id, since=None,
                                  since_rev=None):
                query = {"node_id": node_id, "workflow_id": workflow_id}
                if since is not None:
                    query["since"] = str(since)
                if since_rev is not None:
                    query["since_rev"] = str(since_rev)
                request = types.SimpleNamespace(query=query)
                return (await routes[("GET", "/zx21/output")](request)).payload

            resp = asyncio.run(_get_output("7", "wf-1"))
            check("output endpoint returns saved text",
                  resp["text"] == "hello" and resp["workflow_id"] == "wf-1")
            check("output endpoint returns revision",
                  isinstance(resp["revision"], int) and resp["revision"] > 0)
            missing = asyncio.run(_get_output("7", "wf-2"))
            check("output endpoint scoped by workflow", missing["text"] is None)

            same = asyncio.run(_get_output(
                "7", "wf-1", since_rev=resp["revision"]))
            check("unchanged revision not retransmitted",
                  same.get("unchanged") is True and "text" not in same)
            newer = asyncio.run(_get_output(
                "7", "wf-1", since_rev=resp["revision"] - 1))
            check("newer revision returned with text", newer.get("text") == "hello")

            # Legacy timestamp-based `since` still works for older JS builds.
            legacy = asyncio.run(_get_output("7", "wf-1", since=resp["ts"]))
            check("legacy ts since still supported",
                  legacy.get("unchanged") is True)

            # Two updates within the same clock tick must still be detected.
            orig_time = pkg_text.time.time
            pkg_text.time.time = lambda: 1000.0
            try:
                pkg_text.record_output("6", "first", workflow_id="wf-1")
                first = asyncio.run(_get_output("6", "wf-1"))
                pkg_text.record_output("6", "second", workflow_id="wf-1")
                second = asyncio.run(_get_output("6", "wf-1"))
                same_tick = asyncio.run(_get_output(
                    "6", "wf-1", since_rev=first["revision"]))
            finally:
                pkg_text.time.time = orig_time
            check("revision increases on same timestamp",
                  second["revision"] > first["revision"])
            check("update in same clock tick is not suppressed",
                  same_tick.get("text") == "second"
                  and same_tick.get("unchanged") is not True)

            pkg_text.record_output("9", "other", "wf-2")
            batch = asyncio.run(_call("/zx21/outputs", {
                "workflow_id": "wf-1",
                "nodes": {"7": None, "6": second["revision"], "9": None},
            }))
            check("batch skips unchanged and foreign outputs",
                  list(batch["outputs"]) == ["7"]
                  and batch["outputs"]["7"]["text"] == "hello")
            check("malformed batch rejected",
                  "error" in asyncio.run(_call("/zx21/outputs", [])))
            pkg_text.record_output("8", "orphan", workflow_id="")
            check("empty workflow id is not stored",
                  pkg_text.get_last_output("8", "")["text"] is None
                  and ":8" not in pkg_text._LAST_OUTPUTS)
            zero = asyncio.run(_get_output(
                "8", "00000000-0000-0000-0000-000000000000"))
            check("zero workflow id is treated as empty",
                  zero["text"] is None and zero["workflow_id"] == "")
        finally:
            pkg_text._flush_store()
            pkg_text.STORE_FILE = old_store
            pkg_text._LAST_OUTPUTS.clear()

    # cache hygiene: bounded size, fingerprinted keys, expired entries purged
    pkg.LLMModelSelector.fetch_models = staticmethod(
        lambda base_url, api_key: ["m"])
    pkg._MODEL_CACHE.clear()
    for i in range(40):
        async def _body_i(i=i):
            return {"base_url": f"https://cache{i}/v1", "api_key": f"key-{i}",
                    "force": True}
        asyncio.run(routes[("POST", "/zx21/models")](
            types.SimpleNamespace(json=_body_i)))
    check("model cache bounded", len(pkg._MODEL_CACHE) <= 32,
          f"size={len(pkg._MODEL_CACHE)}")
    check("raw api keys not in cache keys",
          not any("key-" in str(k) for k in pkg._MODEL_CACHE))
    stale_key = ("https://stale/v1", "0" * 16)
    pkg._MODEL_CACHE[stale_key] = (0.0, ["old"])  # timestamp far in the past
    async def _body_refresh():
        return {"base_url": "https://fresh/v1", "api_key": "", "force": True}
    asyncio.run(routes[("POST", "/zx21/models")](
        types.SimpleNamespace(json=_body_refresh)))
    check("expired entries purged on write", stale_key not in pkg._MODEL_CACHE)


def test_history_saves_without_reasoning():
    import json
    import tempfile

    loader = Loader()
    with tempfile.TemporaryDirectory() as tmp:
        loader._PERSISTENT_HISTORY_FILE = Path(tmp) / "history.json"
        loader._save_persistent_turn(
            prompt="p" * 25, response="r" * 25, )
        data = json.loads(loader._PERSISTENT_HISTORY_FILE.read_text("utf-8"))
    check("history entry fields", set(data[-1]) == {"timestamp", "prompt", "response"})
    check("history text capped at 20k",
          len(data[-1]["prompt"]) == 25 and len(data[-1]["response"]) == 25)
    huge = "x" * 25001
    with tempfile.TemporaryDirectory() as tmp:
        loader._PERSISTENT_HISTORY_FILE = Path(tmp) / "history.json"
        loader._save_persistent_turn(prompt=huge, response="")
        data = json.loads(loader._PERSISTENT_HISTORY_FILE.read_text("utf-8"))
    check("oversized field truncated",
          len(data[-1]["prompt"]) == 20000 + len("...[truncated]")
          and data[-1]["prompt"].endswith("...[truncated]"))


def test_text_output_node():
    check("format None", text_output._format_value(None) == "None")
    check("format str", text_output._format_value("hello") == "hello")
    check("format int", text_output._format_value(42) == "42")
    check("format bool", text_output._format_value(True) == "True")
    check("format dict", text_output._format_value({"a": "б"}) == '{"a": "б"}')

    node = text_output.ZX21TextOutput()
    text_output._LAST_OUTPUTS.clear()
    old_store = text_output.STORE_FILE
    with tempfile.TemporaryDirectory() as tmp:
        text_output.STORE_FILE = Path(tmp) / "outputs.json"
        try:
            out = node.show(
                text="hello", unique_id="3",
                extra_pnginfo={"workflow": {"id": "wf-1"}},
            )
            check("show returns ui text", out == {"ui": {"text": ["hello"]}})
            check("store keyed by workflow+node",
                  text_output.get_last_output("3", "wf-1")["text"] == "hello")
            check("other workflow isolated",
                  text_output.get_last_output("3", "wf-2")["text"] is None)

            text_output.record_output("4", "burst", "wf-1")
            timer = text_output._SAVE_TIMER
            if timer:
                timer.join(timeout=3)
            text_output._LAST_OUTPUTS.clear()
            text_output._load_store()
            check("delayed write includes latest output",
                  text_output.get_last_output("4", "wf-1")["text"] == "burst")
            check("store persisted on disk",
                  text_output.get_last_output("3", "wf-1")["text"] == "hello")

            big = "x" * (text_output.TEXT_LIMIT + 5)
            text_output.record_output("4", big, "wf-1")
            stored = text_output.get_last_output("4", "wf-1")["text"]
            check("long output truncated",
                  stored.endswith("...[truncated]")
                  and len(stored) == text_output.TEXT_LIMIT + len("...[truncated]"))

            # show() must apply the limit once, so the UI value and the stored
            # value are identical (a later sync cannot shrink the live text).
            shown = node.show(
                text=big, unique_id="5",
                extra_pnginfo={"workflow": {"id": "wf-1"}},
            )["ui"]["text"][0]
            stored_shown = text_output.get_last_output("5", "wf-1")["text"]
            check("ui and store use the same truncated text",
                  shown == stored_shown and shown.endswith("...[truncated]"))
            check("truncation is idempotent",
                  text_output._truncate_text(shown) == shown)

            # Missing/zero workflow id: no durable storage.
            node.show(text="api-run", unique_id="6", extra_pnginfo=None)
            check("missing workflow id not stored",
                  text_output.get_last_output("6", "")["text"] is None)
            node.show(
                text="api-run", unique_id="7",
                extra_pnginfo={"workflow": {
                    "id": "00000000-0000-0000-0000-000000000000"}},
            )
            check("zero workflow id not stored",
                  text_output.get_last_output("7", "")["text"] is None)

            # Lone surrogate: must not crash or leave a .tmp file behind.
            bad = "bad" + chr(0xD800)
            text_output.record_output("1", bad, "wf-1")
            stored_bad = text_output.get_last_output("1", "wf-1")["text"]
            check("lone surrogate saved without error", stored_bad == bad)
            text_output._flush_store()
            leftover_tmp = Path(str(text_output.STORE_FILE) + ".tmp")
            check("no tmp left after surrogate write", not leftover_tmp.exists())
            text_output._LAST_OUTPUTS.clear()
            text_output._load_store()
            check("surrogate survives reload",
                  text_output.get_last_output("1", "wf-1")["text"] == bad)

            # Failed replace must not leave a .tmp file behind.
            blocked = Path(tmp) / "blocked"
            blocked.mkdir()
            text_output.STORE_FILE = blocked
            text_output.record_output("9", "private text", "wf-1")
            text_output._flush_store()
            leftover = Path(str(blocked) + ".tmp")
            check("tmp file cleaned on failure", not leftover.exists())
        finally:
            text_output._flush_store()
            text_output.STORE_FILE = old_store
            text_output._LAST_OUTPUTS.clear()


def test_v11():
    import nodes.model_selector as selector
    import types
    loader = Loader()
    keys = [loader._memory_key("1", "url", "m", "", "key", wf)
            for wf in ("a", "b", "c")]
    a, b, c = keys
    with patch.object(Loader, "SESSION_LIMIT", 2), patch("time.monotonic") as clock:
        clock.return_value = 1
        loader._remember_turn(a, "first", "answer")
        check("workflows isolated", not loader._get_history(b))
        loader._remember_turn(b, "second", "answer")
        loader._get_history(a)
        loader._remember_turn(c, "third", "answer")
        check("least recently used evicted", not loader._get_history(b))
        loader._clear_memory("1", "c")
        check("clear scoped to one workflow",
              not loader._get_history(c) and bool(loader._get_history(a)))
        clock.return_value += Loader.SESSION_TTL
        check("idle conversation expires", not loader._get_history(a))

    with patch.object(selector, "_MODEL_LISTS", {}):
        selector.record_models("url", ["x", "y"], "a")
        selector.record_models("url", ["y", "z"], "b")
        check("model options stable across accounts",
              selector.all_model_options() == selector.FALLBACK_MODELS + ["x", "y", "z"])
        for i in range(50):
            selector.record_models(str(i), ["x"])
        check("bounded option cache", len(selector._MODEL_LISTS) == 32)

    try:
        import numpy as np
        import PIL
    except ImportError:
        return

    transfers = []

    class Tensor:
        ndim = 4

        def __init__(self, count):
            self.count = count

        def __getitem__(self, index):
            return Tensor(len(range(self.count)[index]))

        def detach(self):
            return self

        def cpu(self):
            transfers.append(self.count)
            return self

        def numpy(self):
            return np.zeros((self.count, 4, 4, 3), dtype=np.float32)

    with patch.dict(sys.modules, torch=types.SimpleNamespace(Tensor=Tensor)):
        images = loader._encode_images(Tensor(100))
        check("batch sliced before CPU transfer", transfers == [8] and len(images) == 8)


if __name__ == "__main__":
    test_v11()
    test_reasoning_extraction()
    test_history_clamp()
    test_memory_key()
    test_url_and_retry()
    test_content_building()
    test_image_encoding()
    test_http_routes()
    test_history_saves_without_reasoning()
    test_text_output_node()
    print(f"\nall {CHECKS} checks passed")
