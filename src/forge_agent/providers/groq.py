"""Groq chat-completions provider."""

from __future__ import annotations

import httpx

from forge_agent.config import ProviderConfig


class GroqProvider:
    """Send prompts to Groq's OpenAI-compatible chat completions API."""

    def __init__(self, config: ProviderConfig) -> None:
        self._config = config

    def ask(self, prompt: str) -> str:
        """Send a prompt to Groq and return the model's response."""
        try:
            response = httpx.post(
                f"{self._config.base_url}/chat/completions",
                headers={
                    "Authorization": (
                        f"Bearer {self._config.api_key.get_secret_value()}"
                    )
                },
                json={
                    "model": self._config.model,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=self._config.timeout,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text
            raise RuntimeError(
                f"Groq returned HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Could not connect to Groq: {exc}") from exc

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Groq returned an unexpected response.") from exc

        if not isinstance(content, str):
            raise RuntimeError("Groq returned an unexpected response.")

        return content
