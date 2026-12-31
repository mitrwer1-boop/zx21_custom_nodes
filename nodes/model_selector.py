"""Model selector node: picks a model id from the provider's /models list."""

import hashlib
import threading
from typing import Any, Dict, List, Tuple

try:
    from .api_client import LLMClient
except ImportError:
    from api_client import LLMClient


# Known-good defaults so the node is usable even before the frontend has
# fetched anything (e.g. right after a server restart).
FALLBACK_MODELS = [
    "deepseek/deepseek-v4.1-flash",
    "deepseek/deepseek-v4.1-flash:thinking",
    "deepseek/deepseek-v4-flash-latest",
]

# (base_url, account fingerprint) -> model ids, filled by the /zx21/models endpoint.
# INPUT_TYPES reads this cache, so ComfyUI's server-side "value not in list"
# validation accepts options from recently used providers.
_OPTIONS_LOCK = threading.Lock()
_MODEL_LIST_LIMIT = 32
_MODEL_LISTS: Dict[Tuple[str, str], List[str]] = {}


def key_fingerprint(api_key: str) -> str:
    """Short stable fingerprint of an API key.

    Used wherever a key only needs to be told apart (memory keys, cache
    keys) so raw keys never end up stored as identifiers.
    """
    return hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()[:16]


def record_models(base_url: str, models: List[str], fingerprint: str = "") -> None:
    """Store the ids returned for one base_url (used by INPUT_TYPES)."""
    base_url = (base_url or "").strip().rstrip("/")
    if not base_url or not models:
        return
    with _OPTIONS_LOCK:
        key = (base_url, fingerprint)
        _MODEL_LISTS.pop(key, None)
        _MODEL_LISTS[key] = list(models)
        if len(_MODEL_LISTS) > _MODEL_LIST_LIMIT:
            del _MODEL_LISTS[next(iter(_MODEL_LISTS))]


def all_model_options() -> List[str]:
    """Deduplicate in insertion order, retaining defaults first."""
    with _OPTIONS_LOCK:
        lists = tuple(_MODEL_LISTS.values())
    merged = dict.fromkeys(FALLBACK_MODELS)
    for models in lists:
        merged.update(dict.fromkeys(models))
    return list(merged)


def tokens(value):
    if isinstance(value, list):
        return {str(x).lower() for x in value}
    return set()


def describe(entries):
    result = {}
    for item in entries:
        if isinstance(item, str):
            item = {"id": item}
        if not isinstance(item, dict):
            continue
        name = item.get("id") or item.get("name") or item.get("model")
        if not isinstance(name, str) or not name:
            continue
        arch = item.get("architecture")
        arch = arch if isinstance(arch, dict) else {}
        features = item.get("capabilities")
        flags = features if isinstance(features, dict) else {}
        inputs = tokens(item.get("input_modalities")) | tokens(arch.get("input_modalities"))
        tags = tokens(features) | tokens(item.get("supported_parameters")) | tokens(item.get("tags"))
        provider = item.get("provider") or (name.split("/")[0] if "/" in name else item.get("owned_by"))
        context = (item.get("context_length") or item.get("context_window")
                   or item.get("contextLength") or item.get("max_context_length"))
        result[name] = {
            "provider": provider if isinstance(provider, str) else "",
            "context": int(context) if str(context).isdigit() and len(str(context)) < 12 and str(context).isascii() else None,
            "vision": bool("image" in inputs or "vision" in tags or flags.get("vision") is True
                           or item.get("supportsVision") is True or item.get("supports_vision") is True or item.get("vision") is True),
            "reasoning": bool(tags & {"reasoning", "reasoning_effort", "thinking"}
                              or flags.get("reasoning") is True or item.get("reasoning") is True
                              or item.get("supportsReasoning") is True or item.get("supports_reasoning") is True or name.endswith(":thinking")),
        }
    return result


class LLMModelSelector:
    """Dropdown with the models the API server reports.

    The list is filled by the frontend (web/js/model_selector.js) through
    /zx21/models.  The node simply outputs the selected id as a
    STRING, so it can be plugged into the `model` input of the LLM node
    (right-click the model widget -> Convert to input).
    """

    TAG = "[zx21]"

    @classmethod
    def INPUT_TYPES(cls):
        options = all_model_options()
        default = FALLBACK_MODELS[0] if FALLBACK_MODELS[0] in options else (
            options[0] if options else ""
        )

        return {
            "required": {
                "base_url": ("STRING", {
                    "default": "https://nano-gpt.com/api/v1",
                    "placeholder": "https://nano-gpt.com/api/v1",
                    "tooltip": "API base URL; the list is read from "
                               "<base_url>/models",
                }),
                "api_key": ("STRING", {
                    "default": "",
                    "placeholder": "sk-...",
                    "tooltip": "API key. Optional for servers that list models "
                               "without auth (nanoGPT does).",
                }),
                "model": (options, {
                    "default": default,
                    "tooltip": "Filled from the API. Right-click the node and "
                               "pick 'Refresh model list' to re-fetch.",
                }),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("model",)
    FUNCTION = "get_model"
    CATEGORY = "zx21/LLM"

    @staticmethod
    def fetch_models(base_url: str, api_key: str) -> list:
        """Read raw entries from <base_url>/models including optional metadata."""
        client = LLMClient(base_url.strip(), api_key.strip(), timeout=30)
        data = client.list_models()

        entries: List[Any] = []
        if isinstance(data, dict):
            entries = data.get("data") or data.get("models") or []
        elif isinstance(data, list):
            entries = data

        return entries if isinstance(entries, list) else []

    def get_model(self, base_url: str, api_key: str, model: str) -> Tuple[str]:
        model = (model or "").strip()

        if not model or model.startswith("("):
            raise ValueError(
                "Model list is not loaded yet. Right-click the LLM Model "
                "Selector node and choose 'Refresh model list'."
            )

        return (model,)


NODE_CLASS_MAPPINGS = {
    "LLMModelSelector": LLMModelSelector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LLMModelSelector": "LLM Model Selector",
}
