"""LLM client abstractions for dynamic agent loops."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.error import URLError
from urllib.request import Request, urlopen

from skin_ai.config import PROJECT_ROOT


class LLMUnavailable(RuntimeError):
    """Raised when an LLM backend cannot be reached or configured."""



@dataclass(frozen=True)
class LLMToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def as_openai_tool_call(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments),
            },
        }


@dataclass(frozen=True)
class LLMResponse:
    content: str = ""
    tool_calls: list[LLMToolCall] = field(default_factory=list)


@dataclass(frozen=True)
class LLMProviderConfig:
    provider: str
    base_url: str
    default_model: str
    api_key_env: str


class LLMClient(Protocol):
    """Protocol implemented by chat models that support optional tool calls."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
    ) -> LLMResponse:
        raise NotImplementedError


class OpenAICompatibleLLMClient:
    """Minimal OpenAI-compatible chat completions client using the standard library."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: int = 45,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except URLError as exc:
            raise LLMUnavailable(f"LLM request failed: {exc}") from exc

        message = data["choices"][0]["message"]
        tool_calls = []
        for raw_call in message.get("tool_calls") or []:
            function = raw_call.get("function", {})
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}
            tool_calls.append(
                LLMToolCall(
                    id=raw_call.get("id", function.get("name", "tool_call")),
                    name=function.get("name", ""),
                    arguments=arguments,
                )
            )
        return LLMResponse(content=message.get("content") or "", tool_calls=tool_calls)


def _load_provider_config(
    provider_name: str | None = None,
    config_path: Path | None = None,
) -> LLMProviderConfig:
    path = config_path or PROJECT_ROOT / "configs" / "llm_providers.json"
    fallback = LLMProviderConfig(
        provider="openai_compatible",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        api_key_env="SKIN_AI_LLM_API_KEY",
    )
    if not path.exists():
        return fallback

    data = json.loads(path.read_text(encoding="utf-8"))
    provider = provider_name or data.get("default_provider") or fallback.provider
    provider_config = data.get("providers", {}).get(provider)
    if not provider_config:
        return fallback

    return LLMProviderConfig(
        provider=provider,
        base_url=provider_config.get("base_url", fallback.base_url),
        default_model=provider_config.get("default_model", fallback.default_model),
        api_key_env=provider_config.get("api_key_env", fallback.api_key_env),
    )


def llm_client_from_env(
    provider_name: str | None = None,
    config_path: Path | None = None,
) -> LLMClient | None:
    provider = provider_name or os.getenv("SKIN_AI_LLM_PROVIDER")
    provider_config = _load_provider_config(provider, config_path)
    api_key = os.getenv("SKIN_AI_LLM_API_KEY") or os.getenv(provider_config.api_key_env)
    if not api_key:
        return None
    model = os.getenv("SKIN_AI_LLM_MODEL", provider_config.default_model)
    base_url = os.getenv("SKIN_AI_LLM_BASE_URL", provider_config.base_url)
    return OpenAICompatibleLLMClient(api_key=api_key, model=model, base_url=base_url)
