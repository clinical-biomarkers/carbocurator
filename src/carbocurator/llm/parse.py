"""Parsing of model output into a JSON object."""
from __future__ import annotations

import json
import re
from typing import Any


class EmptyResponseError(ValueError):
    """Raised when a chat invocation returns no usable response content."""


# Backwards-compatible name used before the llm/ package existed.
EmptyOllamaResponseError = EmptyResponseError


def extract_json(text: str) -> dict[str, Any]:
    payload = text.strip()
    if not payload:
        raise EmptyResponseError("ChatOllama returned blank content.")

    if payload.startswith("```"):
        payload = re.sub(r"^```(?:json)?\s*|\s*```$", "", payload, flags=re.DOTALL).strip()
    if not payload:
        raise EmptyResponseError("ChatOllama returned blank content after stripping code fence.")

    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", payload, flags=re.DOTALL)
        if not match:
            raise
        obj = json.loads(match.group(0))

    if not isinstance(obj, dict):
        raise ValueError("Expected a top-level JSON object from ChatOllama.")
    return obj


_extract_json = extract_json
