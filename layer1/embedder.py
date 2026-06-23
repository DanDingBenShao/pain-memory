"""Pain Memory Embedder — multi-backend with automatic fallback.

Backends (tried in order):
  1. sentence-transformers BAAI/bge-base-zh-v1.5 (768d) — local, cached
  2. Ollama BGE-M3 (1024d) — if available
  3. SHA256 deterministic mock (1024d) — always works, no semantic similarity
"""

from __future__ import annotations
import hashlib
import os
from pathlib import Path

# Force offline mode — HuggingFace is blocked in China.
# Must be set BEFORE any transformers import.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np

# Default dimension. When using sentence-transformers, this auto-adjusts.
EMB_DIM = 768


class PainEmbedder:
    """Embedder for Pain Memory with automatic backend selection.

    Tries: sentence-transformers -> Ollama -> Mock fallback.
    """

    def __init__(
        self,
        model: str = "BAAI/bge-base-zh-v1.5",
        ollama_model: str = "bge-m3:latest",
        ollama_url: str = "http://localhost:11434",
    ):
        self.model = model
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url.rstrip("/")
        self.dim = EMB_DIM
        self._st_model = None
        self._init_sentence_transformers()

    def _init_sentence_transformers(self) -> None:
        """Try to load from sentence-transformers (primary backend)."""
        try:
            import sys as _sys
            _old_stderr = _sys.stderr
            _null = open(os.devnull, "w")
            _sys.stderr = _null
            try:
                from sentence_transformers import SentenceTransformer
                self._st_model = SentenceTransformer(self.model)
            finally:
                _sys.stderr = _old_stderr
                _null.close()
            self.dim = self._st_model.get_embedding_dimension() if hasattr(self._st_model, "get_embedding_dimension") else self._st_model.get_sentence_embedding_dimension()
            global EMB_DIM
            EMB_DIM = self.dim
        except Exception:
            self._st_model = None

    def embed(self, text: str) -> np.ndarray:
        """Embed text into a normalized vector."""

        # 1) sentence-transformers (primary)
        if self._st_model is not None:
            try:
                vec = self._st_model.encode(
                    text, normalize_embeddings=True, show_progress_bar=False
                )
                arr = np.asarray(vec, dtype=np.float32).ravel()
                if arr.size > 0:
                    return arr
            except Exception:
                pass

        # 2) Ollama (fallback)
        try:
            return self._ollama_embed(text)
        except Exception:
            pass

        # 3) Mock (last resort)
        return self._mock_embed(text)

    def _ollama_embed(self, text: str) -> np.ndarray:
        import json
        import urllib.request

        url = f"{self.ollama_url}/api/embeddings"
        payload = json.dumps({"model": self.ollama_model, "prompt": text}).encode()
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())

        vec = np.array(result.get("embedding", []), dtype=np.float32).ravel()
        if vec.size == 0:
            return self._mock_embed(text)

        dim = vec.size
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec = vec / norm
        return vec

    @staticmethod
    def _mock_embed(text: str) -> np.ndarray:
        """SHA256 deterministic pseudo-embeddings (no semantic similarity)."""
        h = hashlib.sha256(text.encode()).digest()
        seed = int.from_bytes(h[:4], "little")
        rng = np.random.RandomState(seed)
        vec = rng.randn(1024).astype(np.float32)
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Batch embed — uses ST directly when available."""
        if self._st_model is not None:
            try:
                vecs = self._st_model.encode(
                    texts, normalize_embeddings=True, show_progress_bar=False
                )
                return np.asarray(vecs, dtype=np.float32)
            except Exception:
                pass
        return np.array([self.embed(t) for t in texts], dtype=np.float32)
