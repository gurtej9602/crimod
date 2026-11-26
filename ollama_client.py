"""Lightweight HTTP client for local Ollama inference."""

from __future__ import annotations

import os
from typing import Any

import requests

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

# Preferred smallest Llama models first
PREFERRED_MODEL_ORDER = (
    "llama3.2:1b",
    "neolinschen/llama-coding:1b",
    "llama3.2:3b",
    "llama3.1:8b",
    "llama3:latest",
)


class OllamaClient:
    """Minimal wrapper around Ollama's local REST API."""

    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def list_models_info(self) -> list[dict[str, Any]]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2.0)
            resp.raise_for_status()
            return resp.json().get("models", [])
        except Exception:
            return []

    def list_models(self) -> list[str]:
        models = self.list_models_info()
        # Sort smallest first so lightweight models are easy to spot
        models_sorted = sorted(models, key=lambda m: m.get("size", float("inf")))
        return [m["name"] for m in models_sorted if "name" in m]

    def is_available(self) -> bool:
        return len(self.list_models_info()) > 0

    def pick_default_model(self) -> str | None:
        available = self.list_models()
        if not available:
            return None
        for preferred in PREFERRED_MODEL_ORDER:
            if preferred in available:
                return preferred
        # Otherwise prefer any llama 1b/3b model, then any llama, then smallest available
        for name in available:
            if "llama" in name.lower() and ("1b" in name.lower() or "3b" in name.lower()):
                return name
        for name in available:
            if "llama" in name.lower():
                return name
        return available[0]

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
    ) -> str:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()
