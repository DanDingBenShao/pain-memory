#!/usr/bin/env python3
"""Pain Memory Embedding Server — persistent model process.

Loads sentence-transformers BAAI/bge-base-zh-v1.5 once at startup (~13s),
then serves embedding requests over HTTP. Hook scripts call this instead
of loading the model per-invocation.

Usage:
    python embedding_server.py [--port 15901] [--idle-timeout 1800]

API:
    GET  /health          → {"status": "ok", "model": "...", "dim": 768}
    POST /embed           → {"embedding": [...], "dim": 768}
           body: {"text": "..."} or {"texts": ["...", "..."]}
    POST /shutdown        → graceful shutdown

Only stdlib — no flask/fastapi dependency.
"""

from __future__ import annotations

import json
import os
import sys
import signal
import socket
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse

# Force offline mode BEFORE any transformers import
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 15901
IDLE_TIMEOUT = int(sys.argv[2]) if len(sys.argv) > 2 else 1800  # 30 min
MODEL_NAME = "BAAI/bge-base-zh-v1.5"


class EmbeddingServer:
    """Holds the loaded model and serves embed requests."""

    def __init__(self):
        self.model = None
        self.dim = 0
        self.last_request_time = time.time()

    def load_model(self):
        """Load the ST model. Called once at startup."""
        import sys as _sys
        _old_stderr = _sys.stderr
        _null = open(os.devnull, "w")
        _sys.stderr = _null
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(MODEL_NAME)
        finally:
            _sys.stderr = _old_stderr
            _null.close()
        if self.model is not None:
            self.dim = (
                self.model.get_embedding_dimension()
                if hasattr(self.model, "get_embedding_dimension")
                else self.model.get_sentence_embedding_dimension()
            )
        return self.model is not None

    def embed(self, text: str) -> list[float]:
        self.last_request_time = time.time()
        vec = self.model.encode(
            text, normalize_embeddings=True, show_progress_bar=False
        )
        arr = np.asarray(vec, dtype=np.float32).ravel()
        return arr.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.last_request_time = time.time()
        vecs = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32).tolist()

    def check_idle(self) -> bool:
        return (time.time() - self.last_request_time) > IDLE_TIMEOUT


_server_state = EmbeddingServer()


class Handler(BaseHTTPRequestHandler):
    """HTTP request handler for embedding API."""

    def log_message(self, format, *args):
        """Suppress default access logs to stderr."""
        pass

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            if _server_state.model is None:
                self._send_json({"status": "loading", "model": MODEL_NAME}, 503)
            else:
                self._send_json({
                    "status": "ok",
                    "model": MODEL_NAME,
                    "dim": _server_state.dim,
                })
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/embed":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length).decode("utf-8")
                data = json.loads(body)
            except (json.JSONDecodeError, ValueError):
                self._send_json({"error": "invalid json"}, 400)
                return

            if _server_state.model is None:
                self._send_json({"error": "model not loaded"}, 503)
                return

            text = data.get("text", "")
            texts = data.get("texts", [])

            try:
                if texts:
                    result = _server_state.embed_batch(texts)
                    self._send_json({
                        "embeddings": result,
                        "dim": _server_state.dim,
                    })
                elif text:
                    result = _server_state.embed(text)
                    self._send_json({
                        "embedding": result,
                        "dim": _server_state.dim,
                    })
                else:
                    self._send_json({"error": "missing 'text' or 'texts'"}, 400)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)

        elif path == "/shutdown":
            self._send_json({"status": "shutting down"})
            threading.Thread(target=_shutdown, daemon=True).start()

        else:
            self._send_json({"error": "not found"}, 404)


def _shutdown():
    time.sleep(0.1)
    os.kill(os.getpid(), signal.SIGTERM)


def _idle_monitor(server: HTTPServer):
    """Background thread: shut down after idle timeout."""
    while True:
        time.sleep(60)
        if _server_state.check_idle():
            print(f"[embedding_server] idle timeout ({IDLE_TIMEOUT}s), shutting down",
                  flush=True)
            server.shutdown()
            return


def is_port_in_use(port: int) -> bool:
    """Check if a port is already in use."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1)
            return s.connect_ex(("127.0.0.1", port)) == 0
    except Exception:
        return False


def main():
    if is_port_in_use(PORT):
        print(f"[embedding_server] port {PORT} already in use, exiting", flush=True)
        sys.exit(1)

    print(f"[embedding_server] loading model {MODEL_NAME}...", flush=True)
    t0 = time.time()
    if not _server_state.load_model():
        print("[embedding_server] failed to load model", flush=True)
        sys.exit(1)
    print(f"[embedding_server] model loaded in {time.time() - t0:.1f}s, "
          f"dim={_server_state.dim}, port={PORT}", flush=True)

    server = HTTPServer(("127.0.0.1", PORT), Handler)

    if IDLE_TIMEOUT > 0:
        monitor = threading.Thread(target=_idle_monitor, args=(server,), daemon=True)
        monitor.start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("[embedding_server] stopped", flush=True)


if __name__ == "__main__":
    main()
