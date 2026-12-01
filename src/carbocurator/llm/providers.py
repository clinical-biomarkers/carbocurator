"""Chat / embedding model construction from a config dict. Provider is chosen by `llm.provider`."""
from __future__ import annotations

from typing import Any, Callable, Dict, Mapping


def _build_chat_kwargs(
    config_data: dict[str, Any],
    model_key: str,
    overrides: Mapping[str, Any] | None,
    format: str | dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge config layers into a flat dict of ChatOllama constructor kwargs.

    Reads from curator agent's config.yaml structure:
      ollama_models:
        <model_key>: "<model_name>"
      ollama_params:
        <model_key>:
          temperature: ...
          num_predict: ...
          ...
    """
    kwargs: dict[str, Any] = {}

    model_name = config_data.get("ollama_models", {}).get(model_key)
    if not model_name:
        raise ValueError(f"No Ollama model configured for '{model_key}' in ollama_models.")
    kwargs["model"] = model_name

    params = (config_data.get("ollama_params", {}) or {}).get(model_key, {}) or {}
    kwargs.update(params)

    if format is not None:
        kwargs["format"] = format
    if overrides:
        kwargs.update(overrides)

    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    return kwargs


def build_chat_ollama(
    *,
    config_data: dict[str, Any],
    model_key: str,
    overrides: Mapping[str, Any] | None = None,
    format: str | dict[str, Any] | None = "json",
) -> Any:
    """Build a ChatOllama instance from project config.

    For tool calling or structured output, pass ``format=None`` and call
    ``.bind_tools()`` or ``.with_structured_output()`` on the returned model.
    """
    try:
        from langchain_ollama import ChatOllama
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The 'langchain-ollama' package is required. Install it in the project env."
        ) from exc

    return ChatOllama(**_build_chat_kwargs(config_data, model_key, overrides, format))


def build_ollama_embeddings(model_name: str = "mxbai-embed-large:335m", host: str | None = None) -> Any:
    from langchain_ollama import OllamaEmbeddings

    kwargs: dict[str, Any] = {"model": model_name}
    if host:
        kwargs["base_url"] = host
    return OllamaEmbeddings(**kwargs)


# provider name -> chat model builder(config_data=, model_key=, overrides=, format=)
CHAT_PROVIDERS: Dict[str, Callable[..., Any]] = {"ollama": build_chat_ollama}


def build_chat_model(config_data: dict[str, Any], model_key: str, *,
                     timeout_seconds: float | None = None) -> Any:
    """Unbound chat model for `model_key`.

    Provider: `config_data["llm"]["provider"]` (default "ollama"). `timeout_seconds`, when given,
    becomes the HTTP client timeout; None leaves the client default (the pipeline's behaviour).
    """
    provider = ((config_data.get("llm") or {}).get("provider") or "ollama")
    builder = CHAT_PROVIDERS[provider]
    overrides = {"client_kwargs": {"timeout": timeout_seconds}} if timeout_seconds is not None else None
    return builder(config_data=config_data, model_key=model_key, overrides=overrides, format=None)
