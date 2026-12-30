"""Durable text output node for ComfyUI.

ComfyUI delivers node results to the browser over a WebSocket tied to the
client that submitted the prompt.  When the tab is hidden, discarded or the
connection drops, the `executed` event can be lost and display nodes keep
showing stale text until the prompt is queued again (cached output).

This node keeps its last value server-side (memory + a small JSON file) and
exposes it through /zx21/output, so the frontend widget can re-sync on
visibility change, reconnect, window focus or page load.

Storage is scoped by (workflow_id, node_id).  Prompts submitted without a
workflow id (headless API clients) are not stored: they have no unique scope
to sync against, so the node simply behaves like a normal display node.
"""

import atexit
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict

TAG = "[zx21]"

STORE_FILE = Path(__file__).with_name("zx21_last_outputs.json")
STORE_LIMIT = 50
TEXT_LIMIT = 100_000
TRUNCATION_MARKER = "...[truncated]"
EMPTY_WORKFLOW_IDS = frozenset({
    "",
    "00000000-0000-0000-0000-000000000000",
})

_STORE_LOCK = threading.Lock()
_WRITE_LOCK = threading.Lock()
_SAVE_TIMER = None
SAVE_DELAY = 0.25
_LAST_OUTPUTS: Dict[str, Dict[str, Any]] = {}
_REVISION_COUNTER = 0


def _normalize_workflow_id(workflow_id: Any) -> str:
    value = str(workflow_id or "").strip()
    if value in EMPTY_WORKFLOW_IDS:
        return ""
    return value


def _truncate_text(text: str) -> str:
    """Apply the output size limit once, idempotently."""
    if len(text) > TEXT_LIMIT and not text.endswith(TRUNCATION_MARKER):
        return text[:TEXT_LIMIT] + TRUNCATION_MARKER
    return text


def _load_store() -> None:
    global _REVISION_COUNTER
    try:
        if not STORE_FILE.exists():
            return
        data = json.loads(STORE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return
        for key, entry in data.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
                continue
            # Ignore legacy/unscoped keys (workflow part must be non-empty).
            workflow_part, _, _node_part = str(key).partition(":")
            if _normalize_workflow_id(workflow_part) == "":
                continue
            revision = int(entry.get("revision") or 0)
            _LAST_OUTPUTS[str(key)] = {
                "text": entry["text"],
                "ts": float(entry.get("ts") or 0.0),
                "revision": revision,
            }
            _REVISION_COUNTER = max(_REVISION_COUNTER, revision)
    except (OSError, ValueError, TypeError) as error:
        print(f"{TAG} could not read last outputs: {error}")


def _flush_store() -> None:
    """Coalesce bursts, but keep reads available during disk writes."""
    global _SAVE_TIMER
    with _WRITE_LOCK:
        with _STORE_LOCK:
            if _SAVE_TIMER is None:
                return
            _SAVE_TIMER.cancel()
            _SAVE_TIMER = None
            snapshot = dict(_LAST_OUTPUTS)
        try:
            _save_snapshot(snapshot)
        except Exception as error:
            print(f"{TAG} could not save last output: {error}")


atexit.register(_flush_store)


def _save_snapshot(snapshot: dict) -> None:
    temporary_file = STORE_FILE.with_name(STORE_FILE.name + ".tmp")
    try:
        # ensure_ascii=True escapes lone surrogates / non-UTF-8-safe strings,
        # so writing the file can never fail with UnicodeEncodeError.
        temporary_file.write_text(
            json.dumps(snapshot, ensure_ascii=True),
            encoding="utf-8",
        )
        temporary_file.replace(STORE_FILE)
    except Exception:
        # Do not leave a temp file with private output text behind.
        try:
            temporary_file.unlink()
        except OSError:
            pass
        raise


def _store_key(workflow_id: str, node_id: str) -> str:
    return f"{workflow_id}:{node_id}"


def _workflow_id_from(extra_pnginfo: Any) -> str:
    try:
        workflow = (extra_pnginfo or {}).get("workflow") or {}
    except AttributeError:
        return ""
    if not isinstance(workflow, dict):
        return ""
    return _normalize_workflow_id(workflow.get("id"))


def record_output(node_id: str, text: str, workflow_id: str = "") -> None:
    """Store the last rendered value for one node id (per workflow).

    Prompts without a workflow id are not stored (see module docstring).
    `revision` is a globally monotonic version used for change detection;
    `ts` is informational only (wall clock can repeat or go backwards).
    """
    global _REVISION_COUNTER, _SAVE_TIMER
    if not node_id:
        return
    workflow_id = _normalize_workflow_id(workflow_id)
    if not workflow_id:
        return
    text = _truncate_text(text)
    key = _store_key(workflow_id, node_id)
    with _STORE_LOCK:
        _REVISION_COUNTER += 1
        _LAST_OUTPUTS[key] = {
            "text": text,
            "ts": time.time(),
            "revision": _REVISION_COUNTER,
            "node_id": str(node_id),
            "workflow_id": workflow_id,
        }
        while len(_LAST_OUTPUTS) > STORE_LIMIT:
            oldest = min(_LAST_OUTPUTS, key=lambda k: _LAST_OUTPUTS[k]["revision"])
            del _LAST_OUTPUTS[oldest]
        if _SAVE_TIMER is None:
            _SAVE_TIMER = threading.Timer(SAVE_DELAY, _flush_store)
            _SAVE_TIMER.daemon = True
            _SAVE_TIMER.start()


def get_last_output(node_id: str, workflow_id: str = "") -> Dict[str, Any]:
    """Return the last rendered value for a node id (or text=None)."""
    workflow_id = _normalize_workflow_id(workflow_id)
    if not workflow_id:
        return {
            "node_id": str(node_id or ""),
            "workflow_id": "",
            "text": None,
            "ts": 0.0,
            "revision": 0,
        }
    key = _store_key(workflow_id, node_id)
    with _STORE_LOCK:
        entry = _LAST_OUTPUTS.get(key)
    if not entry:
        return {
            "node_id": str(node_id or ""),
            "workflow_id": workflow_id,
            "text": None,
            "ts": 0.0,
            "revision": 0,
        }
    return {
        "node_id": str(node_id),
        "workflow_id": workflow_id,
        "text": entry["text"],
        "ts": entry["ts"],
        "revision": int(entry.get("revision") or 0),
    }


def _format_value(value: Any) -> str:
    """Format arbitrary node data as display text."""
    if value is None:
        return "None"
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return str(value)
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        try:
            return str(value)
        except Exception:
            return "value exists, but could not be serialized."


class ZX21TextOutput:
    """Displays any value and keeps it retrievable by the UI after a reload."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("*", {}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "show"
    OUTPUT_NODE = True
    CATEGORY = "zx21/Output"

    def show(self, text=None, unique_id=None, extra_pnginfo=None):
        # Truncate once, before both the UI payload and the stored copy, so a
        # later sync can never replace a longer live value with a shorter one.
        value = _truncate_text(_format_value(text))
        if unique_id:
            record_output(
                str(unique_id),
                value,
                workflow_id=_workflow_id_from(extra_pnginfo),
            )
        return {"ui": {"text": [value]}}


NODE_CLASS_MAPPINGS = {
    "ZX21TextOutput": ZX21TextOutput,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZX21TextOutput": "zx21 Text Output",
}

_load_store()
