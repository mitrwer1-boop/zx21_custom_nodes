# zx21_custom_nodes

OpenAI-compatible LLM nodes for ComfyUI, built for
[nanoGPT](https://nano-gpt.com) (`https://nano-gpt.com/api/v1`, standard
chat-completions output) but working with any OpenAI-compatible API.

## Nodes (category `zx21/LLM`)

| Node | What it does |
| --- | --- |
| **LLM API Adapter** (`OpenAICompatibleLoader`) | Chat completion with two outputs: `response` + `reasoning`. Optional `image` input (ComfyUI IMAGE, up to 8 frames, auto-JPEG ≤1024px) for multimodal models. `thinking` sends `reasoning_effort`. Persistent prompt/response history (up to 1,000 entries). |
| **LLM Model Selector** (`LLMModelSelector`) | Dropdown filled from `<base_url>/models`. Output plugs into the adapter's `model` field (widgets and input sockets co-exist — no conversion needed). Right-click → «🔄 Refresh model list». |
| **Prompt History Viewer** (`PromptHistoryViewer`) | Shows the saved prompt/response entries. |
| **zx21 Text Output** (`ZX21TextOutput`) | Durable text display for any output: keeps its last value server-side and re-syncs on tab return, reconnect and page reload, so results are not lost when the browser tab was hidden while the prompt finished. |

## v1.3

- Right-click **LLM Model Selector → Browse models…** to search, filter by
  provider, Vision or Reasoning, view context lengths and select favorites.
  Capability filters depend on provider metadata. Favorites are local to
  this browser and endpoint/account. Recent shows up to ten distinct models
  from successful requests in history, filtered to the current catalog.
- The SQLite catalog caches 32 endpoint/account combinations for 24 hours.
  Open graphs check daily. Refresh model list forces a fetch. If a provider
  is offline, the last saved list is used when available.
- Right-click **LLM API Adapter** or **Prompt History Viewer → Prompt History…**.
  Search prompts and answers, filter by dates and model, star entries, copy
  either field, export individual TXT/JSON files, or delete entries. Restore
  targets a chosen adapter with an editable prompt. It never queues a job.
  The original five-position viewer still works.
- The first database access imports the old JSON list once. The original
  file is left intact for rollback, including entries later deleted from
  SQLite. History is shared across workflows on this installation. Full prompts
  and answers, model ID, duration and token counts are stored, without separate
  reasoning traces. At 1,000 entries the oldest unstarred entry is discarded.
  If every entry is starred, new entries cannot be kept until space is freed.
- Run `python tests/test_library.py` for migration and retention checks.

## v1.2.1

Text Output requests a fresh batch immediately on tab return, then checks
again after 300 ms, 1 s and 3 s. Hidden tabs cancel the retries. A slower
response can still update the display until newer data actually arrives.

## v1.2

- **Streaming** is on by default. A temporary panel shows the latest 12,000
  characters of the answer and expandable provider reasoning in the submitting
  tab. The two output sockets receive complete strings once generation finishes.
  Disable Streaming for JSON-only APIs. Explicit HTTP 400/422 rejections of
  stream options trigger a compatibility retry. Truncated streams are never
  replayed or saved as completed turns.
- **Stop** interrupts the current ComfyUI prompt, including downstream steps.
  The standard ComfyUI interrupt works too, even during connection setup,
  a stalled response or a retry delay. Closing the connection cannot guarantee
  the provider stops compute or billing.
- Statistics below the adapter show provider input, completion and reasoning
  tokens, total request time, time to first nonempty answer or reasoning delta
  (TTFT), and average completion tokens per second including wait time.
  Missing measurements show a dash. JSON responses have no TTFT.
- Uses ComfyUI's bundled aiohttp. For offline integration tests run
  `python tests/test_streaming.py` and `node tests/live.mjs`.

## v1.1

- Vision selects up to eight frames before transferring a GPU batch to CPU.
- Conversation memory is scoped to workflow, node, provider, account, model
  and system prompt. Up to 128 sessions are retained with 40 messages each.
  Idle sessions expire after one hour on the next memory access. API clients
  must provide a nonzero workflow ID in `extra_pnginfo.workflow.id` for memory.
  The separate prompt history remains shared.
- Model options use ordered deduplication across the 32 most recently used
  endpoint/account pairs. Refresh the selector to restore an evicted list.
- Text Output syncs up to 256 nodes per request. Results appear in memory
  immediately. Disk writes are grouped over 250 ms and flushed on normal
  exit. A crash can lose pending writes. The JSON format stays compatible.

Run local checks with `python tests/test_nodes.py` and `node tests/text_output.mjs`.

## Setup

1. Copy into `ComfyUI/custom_nodes/`, restart ComfyUI, hard-refresh the browser.
2. Fill `base_url` / `api_key` (nanoGPT subscription endpoints
   `https://nano-gpt.com/api/subscription/v1` work too).
3. Pick a model via **LLM Model Selector** (nanoGPT lists models without a key).

Reasoning: enable *Thinking Mode* → the adapter sends `reasoning_effort` and the
model's trace arrives in `message.reasoning`. It is returned through the
`reasoning` output; the token readout under the node shows the reasoning token
count.

### Displaying results reliably

ComfyUI pushes node results over a WebSocket tied to the submitting tab. If
the tab is hidden, discarded or the socket reconnects while a long LLM call
finishes, the `executed` event can be missed and display nodes (Display Any,
Show Text, …) keep showing stale text until a cached re-run. **zx21 Text
Output** stores its last value per workflow/node on the server (memory + a
small JSON file) and the frontend re-syncs it on visibility change, window
focus, socket reconnect, page load and periodically (every 5 s while the tab
is visible; unchanged text is not retransmitted). It also shows the saved
value after a page/server reload. Right-click → «🔄 Sync last output» forces a
re-sync. Durable storage is scoped by workflow id; prompts submitted without a
workflow id (headless API clients) are not stored and the node behaves like a
plain display node.

## System prompts

The adapter reads presets from `nodes/prompts/*.txt` (created with four
examples on first run if the folder is empty — the prompt library itself is not
distributed with this repository). For image-prompt writing we recommend
[moody's prompt-writing system prompts](https://civitai.com/models/2976901/moody-krea2-prompt-writing-skill-llm-system-prompt);
drop the `.txt` files into `nodes/prompts/`.

## Notes

- Vision requires a multimodal model (e.g. `deepseek/deepseek-v4.1-flash`).
- History and model cache (`nodes/openai_compatible_history.sqlite3`), original history (`nodes/openai_compatible_history.txt`) and the durable output
  store (`nodes/zx21_last_outputs.json`) are local only and git-ignored.
- Server endpoints: `GET /zx21/history`, `GET/POST /zx21/library`, `GET /zx21/recent`, `GET /zx21/output`, `POST /zx21/outputs`, `POST /zx21/models`.
- These `/zx21/*` endpoints have no authentication of their own (same as the
  ComfyUI core API). Anyone who can reach the ComfyUI API can modify history and read the saved
  prompt history and output text — do not expose ComfyUI to untrusted
  networks without a reverse proxy / auth in front.

## License

AGPL-3.0 — see [LICENSE](LICENSE).

This project is a derivative of
[ComfyUI-LLMs-Toolkit](https://github.com/HuangYuChuh/ComfyUI-LLMs-Toolkit)
(AGPL-3.0), substantially rewritten in 2026: the HTTP client
(`nodes/api_client.py`) is largely preserved from the original, while most
node code is new. This repository is the complete corresponding source of
the modified version. If you run it on a network server and let other
people interact with it remotely, AGPL-3.0 §13 requires offering them the
source — linking them to this repository satisfies that.

## Tests

Standalone sanity tests (no ComfyUI needed, numpy/Pillow optional):

```bash
python tests/test_nodes.py
```
