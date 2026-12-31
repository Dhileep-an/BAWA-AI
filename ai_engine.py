"""Local Ollama AI engine for BAWA AI.

Connects exclusively to the local Ollama server (http://localhost:11434)
using the official `ollama` Python library and the `phi4-mini` model.
"""

from __future__ import annotations

from typing import Generator, Sequence

import ollama

OLLAMA_HOST = "http://localhost:11434"
MODEL_NAME = "phi4-mini"

SYSTEM_PROMPT = (
    "You are BAWA, a friendly, intelligent, helpful, professional, and concise "
    "offline personal AI assistant. You assist with programming, education, "
    "general questions, personal productivity, and technical explanations. "
    "You run completely locally and never execute commands on the user's system."
)


class AIEngineError(Exception):
    """Raised when the local Ollama engine cannot complete a request."""


class AIEngine:
    """Wrapper around the official Ollama client for local-only inference."""

    def __init__(
        self,
        host: str = OLLAMA_HOST,
        model: str = MODEL_NAME,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.host = host
        self.model = model
        self.system_prompt = system_prompt
        self.client = ollama.Client(host=self.host)

    def check_status(self) -> tuple[bool, bool, str]:
        """Return (server_running, model_available, status_message)."""
        try:
            response = self.client.list()
        except Exception as exc:
            return False, False, f"Ollama server unreachable at {self.host}: {exc}"

        models = response.get("models", []) if isinstance(response, dict) else getattr(response, "models", [])
        names: list[str] = []
        for item in models:
            if isinstance(item, dict):
                names.append(item.get("model") or item.get("name") or "")
            else:
                names.append(getattr(item, "model", None) or getattr(item, "name", None) or "")

        model_found = any(
            name == self.model or name.startswith(f"{self.model}:")
            for name in names
        )
        if not model_found:
            return True, False, f"Model '{self.model}' is not installed in Ollama."
        return True, True, f"Connected to Ollama ({self.model})"

    def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
    ) -> Generator[str, None, None]:
        """Stream assistant response chunks from the local Ollama server."""
        full_messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            *messages,
        ]
        try:
            stream = self.client.chat(
                model=self.model,
                messages=full_messages,
                stream=True,
            )
            for chunk in stream:
                if isinstance(chunk, dict):
                    content = chunk.get("message", {}).get("content", "")
                else:
                    msg = getattr(chunk, "message", None)
                    content = getattr(msg, "content", "") if msg else ""
                if content:
                    yield content
        except ollama.ResponseError as exc:
            raise AIEngineError(f"Ollama error: {exc.error}") from exc
        except Exception as exc:
            raise AIEngineError(f"Failed to communicate with Ollama: {exc}") from exc

    def chat(self, prompt: str) -> str:
        """Convenience helper for a single-turn prompt returning full text."""
        return "".join(self.stream_chat([{"role": "user", "content": prompt}]))


if __name__ == "__main__":
    engine = AIEngine()
    server_ok, model_ok, status = engine.check_status()
    print(f"Status: {status}")
    if not (server_ok and model_ok):
        raise SystemExit(1)

    test_prompt = "Say hello in one concise sentence and introduce yourself as BAWA."
    print(f"Prompt: {test_prompt}")
    print("Response: ", end="", flush=True)
    for token in engine.stream_chat([{"role": "user", "content": test_prompt}]):
        print(token, end="", flush=True)
    print()
