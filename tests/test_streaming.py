"""Offline integration checks with a loopback HTTP server and ComfyUI shims."""
import json
import sys
import tempfile
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nodes.openai_compatible import OpenAICompatibleLoader as Loader

received = []
events = []
cancel = threading.Event()
disconnected = threading.Event()


class Interrupt(BaseException):
    pass


def check():
    if cancel.is_set():
        raise Interrupt()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        received.append(body)
        mode = body["model"]
        if mode in ("stall", "backoff"):
            if mode == "backoff":
                self.send_response(429)
                self.send_header("Retry-After", "60")
                self.end_headers()
            cancel.set()
            self.connection.settimeout(3)
            if not self.connection.recv(1):
                disconnected.set()
            return
        if mode == "fallback" and body.get("stream"):
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"stream not supported")
            return
        if mode == "options" and "stream_options" in body:
            self.send_response(422)
            self.end_headers()
            self.wfile.write(b"unsupported stream_options")
            return
        self.send_response(200)
        if not body.get("stream") or mode == "json":
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"JSON"}}]}')
            return
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b": ping\r\n\r\n")
        for part in [{"reasoning_content": "why"}, {"content": "hi "}, {"content": "мир"}]:
            packet = json.dumps({"choices": [{"delta": part}]}, ensure_ascii=False)
            self.wfile.write(("data: " + packet + "\n\n").encode())
            time.sleep(0.02)
        if mode == "partial":
            return
        if mode == "mid":
            cancel.set()
            self.connection.settimeout(3)
            if not self.connection.recv(1):
                disconnected.set()
            return
        self.wfile.write(b'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":4}}\n\ndata: [DONE]\n\n')


def run():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    loader = Loader()
    stub = types.SimpleNamespace(client_id="client", last_prompt_id="prompt",
                                 send_sync=lambda *args: events.append(args))
    modules = {
        "server": types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=stub)),
        "comfy.model_management": types.SimpleNamespace(
            throw_exception_if_processing_interrupted=check),
    }

    def generate(model, stream=True):
        events.clear()
        return loader.generate(f"http://127.0.0.1:{server.server_port}", "", model,
                               "None (empty)", "test", unique_id="5", stream=stream,
                               enable_memory=True, extra_pnginfo={"workflow": {"id": "wf"}})

    with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
        path = loader._PERSISTENT_HISTORY_FILE = Path(tmp) / "history.json"
        result = generate("sse")
        assert result["result"] == ("hi мир", "why"), result
        stats = result["ui"]["text"][0]
        assert "Output: 4" in stats and "TTFT" in stats and "tok/s" in stats
        assert events[0][1]["state"] == "start" and events[-1][1]["state"] == "done"
        assert all(event[2] == "client" for event in events)
        assert "".join(event[1]["text"] for event in events) == "hi мир"
        assert generate("options")["result"][0] == "hi мир"
        for model, stream in [("fallback", True), ("json", True), ("off", False)]:
            result = generate(model, stream)
            assert result["result"] == ("JSON", ""), result
            assert "TTFT —" in result["ui"]["text"][0]
        assert "stream" not in received[-1]
        path = path.with_suffix(".sqlite3")
        saved = path.read_bytes()
        count = len(received)
        assert "Incomplete" in generate("partial")["result"][0]
        assert len(received) == count + 1
        for model in ("stall", "mid", "backoff"):
            cancel.clear()
            disconnected.clear()
            start = time.monotonic()
            try:
                generate(model)
                raise AssertionError("Interrupt swallowed")
            except Interrupt:
                assert events[-1][1]["state"] == "cancelled"
                assert time.monotonic() - start < 2
                assert disconnected.wait(2)
                assert path.read_bytes() == saved
                assert not any(key[3] == model for key in loader._MEMORY_STORE)
    server.shutdown()
    server.server_close()
    print("Streaming, usage, JSON fallback, truncation and cancellation passed")


if __name__ == "__main__":
    run()
