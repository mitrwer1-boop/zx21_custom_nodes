"""Cancellable OpenAI chat transport. Keep the Comfy execution turn while waiting."""
import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor


def _piece(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(map(_piece, value))
    if isinstance(value, dict):
        return _piece(value.get("text") or value.get("content") or value.get("summary"))
    return ""


async def read_stream(lines, progress):
    answer, reasoning = [], []
    usage = {}
    finished = False
    async for raw in lines:
        line = raw.decode("utf-8-sig").strip()
        if not line or line.startswith((":", "event:", "id:", "retry:")):
            continue
        payload = line.removeprefix("data:").strip()
        if not payload:
            continue
        if payload == "[DONE]":
            finished = True
            break
        data = json.loads(payload)
        if data.get("error"):
            raise ValueError(str(data["error"])[:400])
        if data.get("usage"):
            usage = data["usage"]
        for choice in data.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or choice.get("message") or {}
            text = _piece(delta.get("content"))
            thought = _piece(delta.get("reasoning") or delta.get("reasoning_content")
                             or delta.get("reasoning_details"))
            if text or thought:
                answer.append(text)
                reasoning.append(thought)
                progress(text, thought)
            if choice.get("finish_reason") or choice.get("message"):
                finished = True
    if not finished or not answer:
        raise ValueError("Incomplete or empty LLM stream")
    message = {"content": "".join(answer), "reasoning": "".join(reasoning)}
    return message["content"], {"choices": [{"message": message}], "usage": usage}


async def request(client, payload, progress, retry_after, retryable):
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=None, connect=30, sock_read=client.timeout)
    body = dict(payload)
    if body.get("stream"):
        body["stream_options"] = {"include_usage": True}
    attempt = 0
    async with aiohttp.ClientSession(timeout=timeout, trust_env=True,
                                     read_bufsize=1024 * 1024) as session:
        while True:
            try:
                async with session.post(client.url, json=body, headers=client._get_headers(),
                                        ssl=client._ctx, allow_redirects=False) as resp:
                    if resp.status in (400, 422):
                        error = (await resp.text())[:1000]
                        # Only downgrade on an explicit parameter rejection.
                        if "stream_options" in body and "stream_options" in error.lower():
                            del body["stream_options"]
                            continue
                        if body.get("stream") and "stream" in error.lower():
                            body.pop("stream_options", None)
                            body.pop("stream")
                            continue
                        raise ValueError(f"HTTP {resp.status} | {error}")
                    if retryable(resp.status) and attempt < client.max_retries:
                        delay = retry_after(resp.headers)
                        if delay is None:
                            delay = client._backoff(attempt, resp.status == 429)
                    elif resp.status != 200:
                        raise ValueError(f"HTTP {resp.status} | {(await resp.text())[:500]}")
                    elif resp.content_type == "text/event-stream" or (
                        body.get("stream") and resp.content_type != "application/json"
                    ):
                        return await read_stream(resp.content, progress)
                    else:
                        data = await resp.json(content_type=None)
                        if not data.get("choices"):
                            raise ValueError(str(data.get("error") or "Missing choices")[:400])
                        message = data["choices"][0].get("message") or {}
                        return message.get("content") or "", data
            except aiohttp.ClientConnectorError as exc:
                if isinstance(exc, aiohttp.ClientSSLError) or attempt >= client.max_retries:
                    raise
                delay = client._backoff(attempt)
            # Never retry ambiguous read failures or a partially delivered stream.
            attempt += 1
            await asyncio.sleep(delay)


async def _watch(operation, check_interrupt):
    task = asyncio.create_task(operation)
    try:
        while not task.done():
            check_interrupt()
            await asyncio.wait({task}, timeout=0.08)
        check_interrupt()
        return task.result()
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def run_chat(operation, check_interrupt):
    # Comfy runs synchronous nodes inside an existing asyncio loop. A private
    # loop lets us cancel pending DNS/connect/read/backoff without nesting it.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="zx21") as pool:
        return pool.submit(asyncio.run, _watch(operation, check_interrupt)).result()


class LiveRun:
    def __init__(self, node_id, workflow_id):
        self.start = time.monotonic()
        self.first = None
        self.summary = ""
        self.last_sent = self.start
        self.parts = []
        self.thoughts = []
        self.server = self.client = None
        self.info = {"node": str(node_id), "workflow_id": workflow_id}
        try:
            from server import PromptServer
            self.server = PromptServer.instance
            self.client = self.server.client_id
            self.info["prompt_id"] = self.server.last_prompt_id
        except (ImportError, AttributeError):
            self.client = None
        self.send("start")

    def send(self, state):
        now = time.monotonic()
        if self.client:
            try:
                self.server.send_sync("zx21.progress", {
                    **self.info, "state": state, "stats": self.summary, "elapsed": round(now - self.start, 2),
                    "text": "".join(self.parts), "reasoning": "".join(self.thoughts),
                }, self.client)
            except Exception:
                self.client = None
        self.parts.clear()
        self.thoughts.clear()
        self.last_sent = now

    def progress(self, text, thought):
        now = time.monotonic()
        first = self.first is None
        if first:
            self.first = now
        self.parts.append(text)
        self.thoughts.append(thought)
        if first or now - self.last_sent >= 0.1:
            self.send("delta")

    def stats(self, usage):
        elapsed = time.monotonic() - self.start
        output = usage.get("completion_tokens")
        speed = f"{output / elapsed:.1f} tok/s" if elapsed and isinstance(output, int) else "—"
        ttft = f"{self.first - self.start:.2f}s" if self.first is not None else "—"
        self.summary = f"Total {elapsed:.2f}s  ·  TTFT {ttft}  ·  Avg {speed}"
        return self.summary
