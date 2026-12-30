"""zx21_custom_nodes — OpenAI-compatible LLM nodes for ComfyUI.

Active nodes (nanoGPT standard output):
    OpenAICompatibleLoader   "LLM API Adapter"          text + vision + reasoning
    LLMModelSelector         "LLM Model Selector"       model list from the API
    PromptHistoryViewer      "Prompt History Viewer"
    ZX21TextOutput           "zx21 Text Output"         durable text display

An optional, non-published `legacy/` subpackage (frozen pre-nanoGPT adapter
for a special-format DeepSeek proxy) is picked up automatically when the
folder is present in a local install.
"""

import asyncio
import threading
import time

from .nodes.api_client import LLMClient
from .nodes.model_selector import (
    NODE_CLASS_MAPPINGS as _SELECTOR_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _SELECTOR_DISPLAY,
    LLMModelSelector,
    key_fingerprint,
    record_models,
)
from .nodes.openai_compatible import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)
from .nodes.prompt_history import (
    NODE_CLASS_MAPPINGS as _HISTORY_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _HISTORY_DISPLAY,
)
from .nodes.text_output import (
    NODE_CLASS_MAPPINGS as _TEXT_OUTPUT_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _TEXT_OUTPUT_DISPLAY,
    get_last_output,
)

NODE_CLASS_MAPPINGS.update(_HISTORY_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_HISTORY_DISPLAY)
NODE_CLASS_MAPPINGS.update(_SELECTOR_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_SELECTOR_DISPLAY)
NODE_CLASS_MAPPINGS.update(_TEXT_OUTPUT_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_TEXT_OUTPUT_DISPLAY)

try:  # optional local-only legacy nodes
    from .legacy.nodes.openai_compatible import (
        NODE_CLASS_MAPPINGS as _LEGACY_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _LEGACY_DISPLAY,
    )
    from .legacy.nodes.prompt_history import (
        NODE_CLASS_MAPPINGS as _LEGACY_HISTORY_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _LEGACY_HISTORY_DISPLAY,
    )
except ImportError:
    _LEGACY_MAPPINGS = {}
    _LEGACY_DISPLAY = {}
    _LEGACY_HISTORY_MAPPINGS = {}
    _LEGACY_HISTORY_DISPLAY = {}

NODE_CLASS_MAPPINGS.update(_LEGACY_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_LEGACY_DISPLAY)
NODE_CLASS_MAPPINGS.update(_LEGACY_HISTORY_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_LEGACY_HISTORY_DISPLAY)

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

# Small read-only endpoints so the frontend can refresh the history viewers
# and the model dropdown without queueing a node.
try:
    from aiohttp import web
    from server import PromptServer

    from .nodes.prompt_history import _load_history

    @PromptServer.instance.routes.get("/zx21/history")
    async def zx21_history(_request):
        return web.json_response(_load_history())

    @PromptServer.instance.routes.get("/zx21/output")
    async def zx21_output(request):
        """Last rendered value of a zx21 Text Output node.

        Query: node_id=...&workflow_id=...[&since_rev=<revision>][&since=<ts>]
        Lets the frontend restore/refresh the text when the WebSocket
        `executed` event was lost (hidden tab, reconnect, page reload).
        `since_rev` (monotonic revision, preferred) or the legacy `since`
        (wall-clock timestamp) avoids resending unchanged text: a tiny
        {"unchanged": true} answer is returned instead.
        """
        node_id = str(request.query.get("node_id", ""))
        workflow_id = str(request.query.get("workflow_id", ""))
        entry = get_last_output(node_id, workflow_id)

        since_rev_raw = request.query.get("since_rev")
        since_ts_raw = request.query.get("since")

        unchanged = False
        if entry["text"] is not None:
            if since_rev_raw is not None:
                try:
                    since_rev = int(float(since_rev_raw))
                except (TypeError, ValueError):
                    since_rev = -1
                if since_rev >= 0 and entry["revision"] <= since_rev:
                    unchanged = True
            elif since_ts_raw is not None:
                try:
                    since_ts = float(since_ts_raw or 0.0)
                except (TypeError, ValueError):
                    since_ts = 0.0
                if since_ts > 0 and entry["ts"] <= since_ts:
                    unchanged = True

        if unchanged:
            return web.json_response({
                "node_id": entry["node_id"],
                "workflow_id": entry["workflow_id"],
                "unchanged": True,
                "ts": entry["ts"],
                "revision": entry["revision"],
            })
        return web.json_response(entry)

    @PromptServer.instance.routes.post("/zx21/outputs")
    async def zx21_outputs(request):
        """Return changed entries only, scoped to one workflow."""
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return web.json_response({"error": "Expected an object"}, status=400)
        workflow_id = body.get("workflow_id")
        nodes = body.get("nodes")
        if (not isinstance(workflow_id, str) or not workflow_id.strip()
                or not isinstance(nodes, dict) or len(nodes) > 256):
            return web.json_response({"error": "Invalid workflow or nodes"}, status=400)
        changed = {}
        for node_id, revision in nodes.items():
            entry = get_last_output(node_id, workflow_id)
            if entry["text"] is not None and entry["revision"] != revision:
                changed[node_id] = entry
        return web.json_response({"outputs": changed})

    try:  # legacy history endpoint only exists when legacy is installed
        from .legacy.nodes.prompt_history import (
            _load_history as _load_legacy_history,
        )

        @PromptServer.instance.routes.get("/zx21/legacy/history")
        async def zx21_legacy_history(_request):
            return web.json_response(_load_legacy_history())
    except ImportError:
        pass

    # ── Model list for the LLM Model Selector node ───────────────────

    # (base_url, api-key fingerprint) -> (timestamp, model ids).  Bounded:
    # expired entries are purged on every write, the oldest entry is evicted
    # when the limit is reached, and raw API keys are never stored.
    _MODEL_CACHE = {}
    _MODEL_CACHE_LIMIT = 32
    _MODEL_CACHE_TTL = 300.0
    _MODEL_CACHE_LOCK = threading.Lock()

    @PromptServer.instance.routes.post("/zx21/models")
    async def zx21_models(request):
        """Return the model ids an OpenAI-compatible server reports.

        Body: {"base_url": "...", "api_key": "...", "force": bool}
        Successful answers are recorded into the selector's option cache, so
        ComfyUI's server-side combo validation accepts the chosen id.
        """
        try:
            body = await request.json()
        except Exception:
            body = {}

        base_url = str(body.get("base_url") or "").strip()
        api_key = str(body.get("api_key") or "").strip()
        force = bool(body.get("force"))

        if not base_url:
            return web.json_response({"models": [], "error": "base_url is empty"})

        now = time.monotonic()

        cache_key = (base_url, key_fingerprint(api_key))

        if not force:
            with _MODEL_CACHE_LOCK:
                cached = _MODEL_CACHE.get(cache_key)
            if cached and now - cached[0] < _MODEL_CACHE_TTL:
                record_models(base_url, cached[1], cache_key[1])
                return web.json_response({
                    "models": cached[1],
                    "count": len(cached[1]),
                    "cached": True,
                })

        try:
            # Run the blocking urllib call in a worker thread so the ComfyUI
            # event loop (shared with the whole UI) never stalls on a slow
            # or unreachable <base_url>/models.
            models = await asyncio.to_thread(
                LLMModelSelector.fetch_models, base_url, api_key
            )
        except Exception as error:
            print(f"[zx21] model list failed for {base_url}: {error}")
            return web.json_response({"models": [], "error": str(error)[:300]})

        record_models(base_url, models, cache_key[1])
        now = time.monotonic()

        with _MODEL_CACHE_LOCK:
            expired = [k for k, (ts, _) in _MODEL_CACHE.items()
                       if now - ts >= _MODEL_CACHE_TTL]
            for k in expired:
                _MODEL_CACHE.pop(k, None)
            if len(_MODEL_CACHE) >= _MODEL_CACHE_LIMIT and cache_key not in _MODEL_CACHE:
                oldest = min(_MODEL_CACHE, key=lambda k: _MODEL_CACHE[k][0])
                _MODEL_CACHE.pop(oldest, None)
            _MODEL_CACHE[cache_key] = (now, models)

        return web.json_response({"models": models, "count": len(models)})
except Exception as _route_error:  # pragma: no cover
    print(f"[zx21] server endpoints unavailable: {_route_error}")
