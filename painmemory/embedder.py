"""Embedding providers with automatic fallback.

Backends tried in order when ``embedder.backend = "auto"``:

1. Local embedding server (persistent process, ~50ms per embed)
2. OpenAI-compatible HTTP embedding API (when configured)
3. Ollama (bge-m3)
4. Direct sentence-transformers (cold start ~13s, lazy)
5. Char n-gram hashing — zero-dep lexical semantics (multilingual)
6. SHA256 deterministic hash mock — always available, no semantics

Every backend returns a **normalized** float32 vector. The dimension is
whatever the active backend produces; indexes store vectors from a single
backend, so switching backends requires re-embedding (see ``pm init``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

from .config import Config, EmbedderConfig

# Force offline mode before any HF import — mirrors the original project
# (HF is blocked in some regions; ST models must already be cached).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# ---------------------------------------------------------------------- #
# Providers
# ---------------------------------------------------------------------- #


class EmbeddingProvider:
    name = "base"
    dim = 0

    def embed(self, text: str) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def embed_batch(self, texts: list[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class LocalServerProvider(EmbeddingProvider):
    """Persistent embedding server (scripts/embed_server.py)."""

    name = "server"

    def __init__(self, url: str, model: str):
        self.url = url.rstrip("/")
        self.model = model
        self.dim = 0
        self._available: bool | None = None

    def _health(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.url}/health")
            with urllib.request.urlopen(req, timeout=1) as resp:
                data = json.loads(resp.read())
                return data.get("status") == "ok"
        except Exception:
            return False

    def ensure(self) -> bool:
        if self._available is None:
            self._available = self._health()
        return self._available

    def _post(self, payload: dict, timeout: float) -> dict | None:
        try:
            req = urllib.request.Request(
                f"{self.url}/embed",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except Exception:
            self._available = None  # re-probe next time
            return None

    def embed(self, text: str) -> np.ndarray | None:
        data = self._post({"text": text}, timeout=10)
        if not data or not data.get("embedding"):
            return None
        vec = np.array(data["embedding"], dtype=np.float32).ravel()
        self.dim = int(vec.size)
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray | None:
        data = self._post({"texts": texts}, timeout=30)
        if not data or not data.get("embeddings"):
            return None
        return np.array(data["embeddings"], dtype=np.float32)


class OpenAICompatProvider(EmbeddingProvider):
    """Any OpenAI-compatible ``/embeddings`` endpoint (OpenAI, Zhipu, vLLM...)."""

    name = "openai"

    def __init__(self, base_url: str, model: str, api_key: str):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.dim = 0

    def _post(self, texts: list[str]) -> np.ndarray | None:
        if not (self.base_url and self.model and self.api_key):
            return None
        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"{self.base_url}/embeddings",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())
            rows = sorted(data["data"], key=lambda d: d.get("index", 0))
            vecs = np.array([r["embedding"] for r in rows], dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.dim = int(vecs.shape[1])
            return vecs / norms
        except Exception:
            return None

    def embed(self, text: str) -> np.ndarray | None:
        out = self._post([text])
        return out[0] if out is not None else None

    def embed_batch(self, texts: list[str]) -> np.ndarray | None:
        return self._post(texts)


class OllamaProvider(EmbeddingProvider):
    name = "ollama"

    def __init__(self, url: str, model: str):
        self.url = url.rstrip("/")
        self.model = model
        self.dim = 0
        self._available: bool | None = None

    def ensure(self) -> bool:
        if self._available is None:
            try:
                req = urllib.request.Request(f"{self.url}/api/tags")
                with urllib.request.urlopen(req, timeout=3) as resp:
                    models = [
                        m.get("name", "")
                        for m in json.loads(resp.read()).get("models", [])
                    ]
                self._available = any(
                    self.model in m or "embed" in m.lower() for m in models
                )
            except Exception:
                self._available = False
        return self._available

    def embed(self, text: str) -> np.ndarray | None:
        try:
            payload = json.dumps(
                {"model": self.model, "prompt": text}
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.url}/api/embeddings",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read())
            vec = np.array(result.get("embedding", []), dtype=np.float32).ravel()
            if vec.size == 0:
                return None
            norm = np.linalg.norm(vec)
            if norm > 1e-8:
                vec = vec / norm
            self.dim = int(vec.size)
            return vec
        except Exception:
            return None


class SentenceTransformerProvider(EmbeddingProvider):
    name = "st"

    def __init__(self, model: str):
        self.model = model
        self.dim = 0
        self._model = None
        self._attempted = False

    def _load(self) -> bool:
        if self._attempted:
            return self._model is not None
        self._attempted = True
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model)
            self.dim = (
                self._model.get_sentence_embedding_dimension()
                if hasattr(self._model, "get_sentence_embedding_dimension")
                else 768
            )
            return True
        except Exception:
            self._model = None
            return False

    def embed(self, text: str) -> np.ndarray | None:
        if not self._load():
            return None
        try:
            vec = self._model.encode(
                text, normalize_embeddings=True, show_progress_bar=False
            )
            arr = np.asarray(vec, dtype=np.float32).ravel()
            self.dim = int(arr.size)
            return arr
        except Exception:
            return None

    def embed_batch(self, texts: list[str]) -> np.ndarray | None:
        if not self._load():
            return None
        try:
            vecs = self._model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
            return np.asarray(vecs, dtype=np.float32)
        except Exception:
            return None


class HashEmbedder(EmbeddingProvider):
    """Deterministic last-resort backend.

    Same text → same unit vector (1024d). No semantics, so cosine matches
    only fire on near-identical text — but the whole pipeline still runs
    with zero dependencies, which matters for CI and first-run UX.
    """

    name = "hash"
    dim = 1024

    def embed(self, text: str) -> np.ndarray:
        h = hashlib.sha256(text.encode("utf-8", errors="replace")).digest()
        seed = int.from_bytes(h[:4], "little")
        rng = np.random.RandomState(seed)
        vec = rng.randn(self.dim).astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-8)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.array([self.embed(t) for t in texts], dtype=np.float32)


class NgramEmbedder(EmbeddingProvider):
    """Zero-dependency lexical-semantics backend: hashed char n-grams.

    Sits between the hash mock and real models: multilingual (works for
    CJK and Latin scripts), deterministic, ~instant, and gives *similar*
    texts meaningful cosine similarity (shared n-grams). No downloads, no
    network — the semantic rung of the fallback ladder.
    """

    name = "ngram"
    dim = 2048

    def _features(self, text: str) -> list[str]:
        text = text.lower()
        feats = ["w:" + w for w in text.split() if len(w) > 1]
        padded = " " + re.sub(r"\s+", " ", text) + " "
        feats += ["g:" + padded[i : i + 3] for i in range(max(0, len(padded) - 2))]
        return feats

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for f in self._features(text):
            d = hashlib.md5(f.encode("utf-8")).digest()
            idx = int.from_bytes(d[:4], "little") % self.dim
            sign = 1.0 if d[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 1e-9:
            vec /= norm
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.array([self.embed(t) for t in texts], dtype=np.float32)


# ---------------------------------------------------------------------- #
# Auto chain
# ---------------------------------------------------------------------- #

_SERVER_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "embed_server.py"


def _start_server(server_url: str) -> bool:
    """Spawn the persistent embedding server and wait for it."""
    try:
        port = int(server_url.rsplit(":", 1)[1])
    except Exception:
        return False
    try:
        kwargs = {}
        if sys.platform == "win32":  # pragma: no cover - platform specific
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.Popen(
            [sys.executable, str(_SERVER_SCRIPT), "--port", str(port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **kwargs,
        )
        import time

        deadline = time.time() + 15
        while time.time() < deadline:
            time.sleep(0.4)
            if proc.poll() is not None:
                return False  # child died (e.g. sentence-transformers broken)
            try:
                req = urllib.request.Request(f"{server_url.rstrip('/')}/health")
                with urllib.request.urlopen(req, timeout=1) as resp:
                    if json.loads(resp.read()).get("status") == "ok":
                        return True
            except Exception:
                pass
        return False
    except Exception:
        return False


class AutoEmbedder(EmbeddingProvider):
    """Provider chain honoring config; remembers the first healthy backend."""

    def __init__(self, cfg: EmbedderConfig | None = None, auto_start_server: bool = True):
        self.cfg = cfg or EmbedderConfig()
        self.auto_start_server = auto_start_server
        self.active: EmbeddingProvider | None = None
        self.dim = 0

    def _providers(self) -> list[EmbeddingProvider]:
        c = self.cfg
        providers: list[EmbeddingProvider] = [
            LocalServerProvider(c.server_url, c.model),
            OpenAICompatProvider(c.openai_base_url, c.openai_model, c.openai_api_key),
            OllamaProvider(c.ollama_url, c.ollama_model),
            SentenceTransformerProvider(c.model),
        ]
        return providers

    def _select(self) -> EmbeddingProvider:
        if self.active is not None:
            return self.active

        c = self.cfg
        if c.backend == "hash":
            self.active = HashEmbedder()
        elif c.backend == "ngram":
            self.active = NgramEmbedder()
        elif c.backend in ("server", "ollama", "openai", "st"):
            wanted = {
                "server": LocalServerProvider(c.server_url, c.model),
                "openai": OpenAICompatProvider(
                    c.openai_base_url, c.openai_model, c.openai_api_key
                ),
                "ollama": OllamaProvider(c.ollama_url, c.ollama_model),
                "st": SentenceTransformerProvider(c.model),
            }[c.backend]
            ok = wanted.ensure() if hasattr(wanted, "ensure") else True
            if ok or c.backend == "st":  # ST loads lazily
                self.active = wanted
            else:
                self.active = HashEmbedder()
        else:  # auto
            for p in self._providers():
                if hasattr(p, "ensure") and not p.ensure():
                    continue
                probe = p.embed("pain memory probe")
                if probe is not None and probe.size > 0:
                    self.active = p
                    break
            if self.active is None:
                # Try starting the local server once, then give up to hash.
                if self.auto_start_server and _start_server(c.server_url):
                    sp = LocalServerProvider(c.server_url, c.model)
                    if sp.embed("pain memory probe") is not None:
                        self.active = sp
                self.active = self.active or NgramEmbedder()

        self.dim = self.active.dim or getattr(self.active, "dim", 0)
        return self.active

    @property
    def backend_name(self) -> str:
        return self._select().name

    def embed(self, text: str) -> np.ndarray:
        vec = self._select().embed(text)
        if vec is None or vec.size == 0:
            vec = HashEmbedder().embed(text)
        self.dim = int(vec.size)
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        out = None
        try:
            out = self._select().embed_batch(texts)
        except Exception:
            out = None
        if out is None or out.size == 0:
            out = np.array([self.embed(t) for t in texts], dtype=np.float32)
        self.dim = int(out.shape[1])
        return out


def make_embedder(cfg: Config | None = None) -> AutoEmbedder:
    return AutoEmbedder((cfg or Config()).embedder)
