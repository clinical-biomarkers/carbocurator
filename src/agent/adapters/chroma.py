from __future__ import annotations

from typing import Any

try:
    from langchain_ollama import OllamaEmbeddings
except ModuleNotFoundError:  # pragma: no cover - environment-dependent fallback
    from langchain_community.embeddings import OllamaEmbeddings


def build_ollama_embeddings(model_name: str = "mxbai-embed-large:335m", host: str | None = None) -> OllamaEmbeddings:
    kwargs: dict[str, Any] = {"model": model_name}
    if host:
        kwargs["base_url"] = host
    return OllamaEmbeddings(**kwargs)
