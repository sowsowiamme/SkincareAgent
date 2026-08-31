import json

from skin_ai.llm import OpenAICompatibleLLMClient, llm_client_from_env


def test_llm_client_from_env_returns_none_without_api_key(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "llm_providers.json"
    config_path.write_text(
        json.dumps(
            {
                "default_provider": "demo",
                "providers": {
                    "demo": {
                        "base_url": "https://example.com/v1",
                        "default_model": "demo-model",
                        "api_key_env": "SKIN_AI_DEMO_API_KEY",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("SKIN_AI_LLM_API_KEY", raising=False)
    monkeypatch.delenv("SKIN_AI_DEMO_API_KEY", raising=False)

    assert llm_client_from_env(config_path=config_path) is None


def test_llm_client_from_env_loads_provider_config(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "llm_providers.json"
    config_path.write_text(
        json.dumps(
            {
                "default_provider": "demo",
                "providers": {
                    "demo": {
                        "base_url": "https://example.com/v1",
                        "default_model": "demo-model",
                        "api_key_env": "SKIN_AI_DEMO_API_KEY",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("SKIN_AI_LLM_API_KEY", raising=False)
    monkeypatch.setenv("SKIN_AI_DEMO_API_KEY", "demo-key")

    client = llm_client_from_env(config_path=config_path)

    assert isinstance(client, OpenAICompatibleLLMClient)
    assert client.api_key == "demo-key"
    assert client.model == "demo-model"
    assert client.base_url == "https://example.com/v1"


def test_llm_client_from_env_allows_generic_overrides(monkeypatch, tmp_path) -> None:
    config_path = tmp_path / "llm_providers.json"
    config_path.write_text(
        json.dumps(
            {
                "default_provider": "demo",
                "providers": {
                    "demo": {
                        "base_url": "https://example.com/v1",
                        "default_model": "demo-model",
                        "api_key_env": "SKIN_AI_DEMO_API_KEY",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SKIN_AI_LLM_API_KEY", "generic-key")
    monkeypatch.setenv("SKIN_AI_LLM_MODEL", "generic-model")
    monkeypatch.setenv("SKIN_AI_LLM_BASE_URL", "https://override.example/v1")

    client = llm_client_from_env(config_path=config_path)

    assert isinstance(client, OpenAICompatibleLLMClient)
    assert client.api_key == "generic-key"
    assert client.model == "generic-model"
    assert client.base_url == "https://override.example/v1"
