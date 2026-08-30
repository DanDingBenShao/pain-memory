#!/usr/bin/env python3
"""Persistent embedding server — loads the model once, serves forever.

The direct sentence-transformers path costs ~13s per cold process start,
which is deadly for per-invocation hooks. This server loads the model once
and serves HTTP; the AutoEmbedder starts it on demand.

Usage:
    python embed_server.py [--port 15901] [--model BAAI/bge-base-zh-v1.5] [--idle-timeout 1800]

API (stdlib-only server, no flask/fastapi):
    GET  /health   → {"status": "ok", "model": "...", "dim": 768}
    POST /embed    → {"embedding": [...]} | {"embeddings": [[...], ...]}
                     body: {"text": "..."} or {"texts": ["...", "..."]}
    POST /shutdown → graceful shutdown
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler

# Force offline mode BEFORE any transformers import
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np

_state = {"model": None, "model_name": "", "dim": 0}


def load_model(name: str):
    from sentence_transformers import SentenceTransformer

    sys.stderr.write(f"[embed_server] loading {name} ...\n")
    sys.stderr.flush()
    t0 = time.time()
    model = SentenceTransformer(name)
    _state["model"] = model
    _state["model_name"] = name
    _state["dim"] = int(
        model.get_sentence_embedding_dimension()
        if hasattr(model, "get_sentence_embedding_dimension")
        else 768
    )
    sys.stderr.write(f"[embed_server] ready in {time.time() - t0:.1f}s (dim={_state['dim']})\n")
    sys.stderr.flush()


def _encode(texts: list[str]) -> np.ndarray:
    vecs = _state["model"].encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence per-request logging
        pass

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            if _state["model"] is None:
                self._send({"status": "loading"}, 503)
            else:
                self._send({"status": "ok", "model": _state["model_name"], "dim": _state["dim"]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/embed":
            self._send({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if "texts" in data:
                vecs = _encode([str(t) for t in data["texts"]])
                self._send({"embeddings": vecs.tolist(), "dim": int(vecs.shape[1])})
            else:
                vec = _encode([str(data.get("text", ""))])[0]
                self._send({"embedding": vec.tolist(), "dim": int(vec.size)})
        except Exception as e:
            self._send({"error": str(e)[:200]}, 500)


class Server(HTTPServer):
    daemon_threads = True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=15901)
    ap.add_argument("--model", default=os.environ.get("PAIN_MEMORY_EMBED_MODEL", "BAAI/bge-base-zh-v1.5"))
    ap.add_argument("--idle-timeout", type=int, default=1800, help="seconds of inactivity before exit")
    args = ap.parse_args()

    # Try to import ST first — if broken, exit loudly instead of hanging.
    try:
        import sentence_transformers  # noqa: F401
    except Exception as e:
        sys.stderr.write(f"[embed_server] sentence-transformers unavailable: {e}\n")
        sys.exit(1)

    threading.Thread(target=load_model, args=(args.model,), daemon=True).start()

    server = Server(("127.0.0.1", args.port), Handler)

    last_access = {"t": time.time()}

    def idle_watch():
        while True:
            time.sleep(30)
            if time.time() - last_access["t"] > args.idle_timeout:
                os._exit(0)

    threading.Thread(target=idle_watch, daemon=True).start()

    original = Handler.handle_one_request

    def handle_one_request(self):
        last_access["t"] = time.time()
        original(self)

    Handler.handle_one_request = handle_one_request  # type: ignore[method-assign]

    sys.stderr.write(f"[embed_server] listening on 127.0.0.1:{args.port}\n")
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
