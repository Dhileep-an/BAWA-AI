"""Local embeddings using Ollama (`nomic-embed-text`).

Connects exclusively to http://localhost:11434 via the official `ollama` library.
"""

from __future__ import annotations

import ollama

OLLAMA_HOST = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"


class EmbeddingError(Exception):
    """Raised when local embedding generation fails."""


class EmbeddingClient:
    """Wrapper around the local Ollama client for text embeddings."""

    def __init__(
        self,
        host: str = OLLAMA_HOST,
        model: str = DEFAULT_EMBED_MODEL,
    ) -> None:
        self.host = host
        self.model = model
        self.client = ollama.Client(host=self.host)

    def check_model(self) -> tuple[bool, str]:
        """Return (available, status_message) for the embedding model."""
        try:
            response = self.client.list()
        except Exception as exc:
            return False, f"Ollama server unreachable at {self.host}: {exc}"

        models = response.get("models", []) if isinstance(response, dict) else getattr(response, "models", [])
        names: list[str] = []
        for item in models:
            if isinstance(item, dict):
                names.append(item.get("model") or item.get("name") or "")
            else:
                names.append(getattr(item, "model", None) or getattr(item, "name", None) or "")

        if any(name == self.model or name.startswith(f"{self.model}:") for name in names):
            return True, f"Embedding model '{self.model}' ready."
        return False, f"Embedding model '{self.model}' is not installed in Ollama."

    def embed(self, text: str) -> list[float]:
        """Generate a single embedding vector for `text`."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise EmbeddingError("Cannot generate embedding for empty text.")
        try:
            response = self.client.embed(model=self.model, input=cleaned)
        except ollama.ResponseError as exc:
            raise EmbeddingError(f"Ollama embedding error: {exc.error}") from exc
        except Exception as exc:
            raise EmbeddingError(f"Failed to connect to Ollama for embeddings: {exc}") from exc

        embeddings = (
            response.get("embeddings")
            if isinstance(response, dict)
            else getattr(response, "embeddings", None)
        )
        if not embeddings or not embeddings[0]:
            raise EmbeddingError("Ollama returned an empty embedding vector.")
        return [float(x) for x in embeddings[0]]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a list of texts."""
        return [self.embed(t) for t in texts]
