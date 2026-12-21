"""Durable text output node for ComfyUI.

ComfyUI delivers node results to the browser over a WebSocket tied to the
client that submitted the prompt.  When the tab is hidden, discarded or the
connection drops, the `executed` event can be lost and display nodes keep
showing stale text until the prompt is queued again (cached output).

This node keeps its last value server-side (memory + a small JSON file) and
exposes it through /zx21/output, so the frontend widget can re-sync on
visibility change, reconnect, window focus or page load.
"""

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict

TAG = "[zx21]"

STORE_FILE = Path(__file__).with_name("zx21_last_outputs.json")
STORE_LIMIT = 50
TEXT_LIMIT = 100_000

_STORE_LOCK = threading.Lock()
_LAST_OUTPUTS: Dict[str, Dict[str, Any]] = {}


def _load_store() -> None:
    try:
        if not STORE_FILE.exists():
            return
        data = json.loads(STORE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return
        for node_id, entry in data.items():
            if isinstance(entry, dict) and isinstance(entry.get("text"), str):
                _LAST_OUTPUTS[str(node_id)] = {
                    "text": entry["text"],
                    "ts": float(entry.get("ts") or 0.0),
                }
    except (OSError, ValueError, TypeError) as error:
        print(f"{TAG} could not read last outputs: {error}")


def _save_store_locked() -> None:
    """Persist the newest STORE_LIMIT entries atomically (caller holds lock)."""
    recent = sorted(
        _LAST_OUTPUTS.items(), key=lambda item: item[1].get("ts", 0.0)
    )[-STORE_LIMIT:]
    _LAST_OUTPUTS.clear()
    _LAST_OUTPUTS.update(dict(recent))

    temporary_file = STORE_FILE.with_name(STORE_FILE.name + ".tmp")
    temporary_file.write_text(
        json.dumps(_LAST_OUTPUTS, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_file.replace(STORE_FILE)


def _store_key(workflow_id: str, node_id: str) -> str:
    return f"{workflow_id or ''}:{node_id}"


def _workflow_id_from(extra_pnginfo: Any) -> str:
    try:
        workflow = (extra_pnginfo or {}).get("workflow") or {}
    except AttributeError:
        return ""
    if not isinstance(workflow, dict):
        return ""
    return str(workflow.get("id") or "")


def record_output(node_id: str, text: str, workflow_id: str = "") -> None:
    """Store the last rendered value for one node id (per workflow)."""
    if not node_id:
        return
    if len(text) > TEXT_LIMIT:
        text = text[:TEXT_LIMIT] + "...[truncated]"
    key = _store_key(workflow_id, node_id)
    with _STORE_LOCK:
        _LAST_OUTPUTS[key] = {
            "text": text,
            "ts": time.time(),
            "node_id": str(node_id),
            "workflow_id": str(workflow_id or ""),
        }
        try:
            _save_store_locked()
        except OSError as error:
            # Persisting is best-effort; the in-memory copy still works.
            print(f"{TAG} could not save last output: {error}")


def get_last_output(node_id: str, workflow_id: str = "") -> Dict[str, Any]:
    """Return the last rendered value for a node id (or text=None)."""
    key = _store_key(workflow_id, node_id)
    with _STORE_LOCK:
        entry = _LAST_OUTPUTS.get(key)
    if not entry:
        return {
            "node_id": str(node_id or ""),
            "workflow_id": str(workflow_id or ""),
            "text": None,
            "ts": 0.0,
        }
    return {
        "node_id": str(node_id),
        "workflow_id": str(workflow_id or ""),
        "text": entry["text"],
        "ts": entry["ts"],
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
        value = _format_value(text)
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
