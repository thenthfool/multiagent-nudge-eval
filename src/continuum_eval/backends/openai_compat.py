"""Zero-dependency OpenAI-compatible backend for Ollama, mlx_lm.server, llama.cpp, LM Studio, and Inkling servers."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from continuum_eval.backends.base import GenerationResult, LocalBackend


def probe_openai_endpoint(base_url: str, timeout_s: float = 1.5) -> dict[str, Any]:
    """Check whether a local OpenAI-compatible server is reachable and list served models."""
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [m.get("id", "") for m in payload.get("data", []) if isinstance(m, dict)]
        return {"reachable": True, "base_url": base_url, "models": models}
    except Exception as exc:
        return {"reachable": False, "base_url": base_url, "models": [], "error": str(exc)}


class OpenAICompatBackend(LocalBackend):
    """Calls any `/v1/chat/completions` endpoint using stdlib `urllib.request`.

    Compatible with:
    - Ollama (`http://localhost:11434/v1`, e.g., `inkling-2-mini`)
    - mlx_lm.server (`http://localhost:8080/v1`, e.g., `mlx-community/Inkling-2-Mini-4bit`)
    - llama-server / llama.cpp (`http://localhost:8080/v1`)
    - LM Studio (`http://localhost:1234/v1`)
    - inkling2-mlx / vLLM / SGLang / Thinking Machines API endpoints
    """

    backend_name = "openai_compat"

    def __init__(
        self,
        model_id: str,
        *,
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "local",
        timeout_s: float = 120.0,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_id=model_id)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.extra_body = dict(extra_body or {})

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> GenerationResult:
        url = f"{self.base_url}/chat/completions"
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **self.extra_body,
        }
        data = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"OpenAI-compatible server error ({exc.code}) at {url}: {err_body[:400]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach local model server at {url}: {exc.reason}. "
                f"Start mlx_lm.server, ollama, llama-server, or LM Studio first."
            ) from exc

        elapsed = time.perf_counter() - t0
        choices = raw.get("choices", [])
        text = ""
        if choices:
            msg = choices[0].get("message", {})
            text = msg.get("content") or ""
            # Some reasoning servers (e.g., Inkling / Qwen thinking) return reasoning_content separately.
            if not text and msg.get("reasoning_content"):
                text = str(msg["reasoning_content"])
        usage = raw.get("usage", {})
        return GenerationResult(
            text=text,
            latency_s=elapsed,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            raw=raw,
        )
