from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class EmptyOllamaResponseError(ValueError):
    """Raised when a chat invocation returns no usable response content."""


# ---------------------------------------------------------------------------
# Response types
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class OllamaInvocationMetadata:
    """Normalized invocation metadata from a ChatOllama response.

    Duration breakdown (all in seconds):
      total = load + prompt_eval + thinking + eval  (roughly)
      thinking_duration = total - (load + prompt_eval + eval)
        -> the phase where reasoning tokens are generated; not exposed by
          Ollama as a named field, so computed as the residual.

    Token breakdown:
      Ollama's ``eval_count`` (output_tokens) covers only the final visible
      response, not the reasoning tokens generated during thinking.
      thinking_tokens is read from ``output_token_details.reasoning`` when
      the LangChain/Ollama layer populates it; otherwise it is estimated
      from the length of reasoning_content (~4 chars per token) and
      thinking_tokens_estimated is set to True.
    """

    model: str | None
    created_at: str | None
    done_reason: str | None
    done: bool | None
    # Durations
    total_duration_seconds: float | None
    load_duration_seconds: float | None
    prompt_eval_duration_seconds: float | None
    thinking_duration_seconds: float | None   # residual: total - (load + prefill + gen)
    eval_duration_seconds: float | None
    # Tokens
    input_tokens: int | None
    thinking_tokens: int | None               # reasoning tokens (exact or estimated)
    thinking_tokens_estimated: bool           # True when derived from reasoning_content length
    output_tokens: int | None
    total_tokens: int | None
    raw_response_metadata: dict[str, Any]
    raw_usage_metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def _extract_json(text: str) -> dict[str, Any]:
    payload = text.strip()
    if not payload:
        raise EmptyOllamaResponseError("ChatOllama returned blank content.")

    if payload.startswith("```"):
        payload = re.sub(r"^```(?:json)?\s*|\s*```$", "", payload, flags=re.DOTALL).strip()
    if not payload:
        raise EmptyOllamaResponseError("ChatOllama returned blank content after stripping code fence.")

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


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def log_invocation_metadata(metadata: OllamaInvocationMetadata) -> None:
    """Print a three-line Ollama invocation summary.

    Line 1 -- status:   model, done flag, done reason, timestamp
    Line 2 -- duration: total | think | load / prefill / gen (all in seconds)
    Line 3 -- tokens:   input | think (~estimated) | output | total
    """
    def _fmt_s(v: float | None, width: int = 1) -> str:
        return f"{v:{width}.1f}s" if v is not None else f"{'?':>{width+1}}"

    def _fmt_n(v: int | None, prefix: str = "", estimated: bool = False) -> str:
        if v is None:
            return f"{prefix}?"
        suffix = "~" if estimated else ""
        return f"{prefix}{v}{suffix}"

    level = "[WARN]" if metadata.done_reason == "length" else "[INFO]"
    timestamp = datetime.now().strftime("%H:%M:%S")
    done_str = str(metadata.done) if metadata.done is not None else "?"
    done_reason = metadata.done_reason or "?"

    # Duration line
    total   = _fmt_s(metadata.total_duration_seconds)
    think_d = _fmt_s(metadata.thinking_duration_seconds)
    load    = _fmt_s(metadata.load_duration_seconds)
    prefill = _fmt_s(metadata.prompt_eval_duration_seconds)
    gen     = _fmt_s(metadata.eval_duration_seconds)

    # Token line
    tok_in    = _fmt_n(metadata.input_tokens,    prefix="in=")
    tok_think = _fmt_n(metadata.thinking_tokens, prefix="think=",
                       estimated=metadata.thinking_tokens_estimated)
    tok_out   = _fmt_n(metadata.output_tokens,   prefix="out=")
    tok_total = _fmt_n(metadata.total_tokens,    prefix="total=")

    print(
        f"{level} {timestamp} | {metadata.model or '?'}  done={done_str} ({done_reason})\n"
        f"                |- duration  total={total} (load={load} fill={prefill} think={think_d} gen={gen})\n"
        f"                +- tokens    {tok_total} ({tok_in} {tok_think} {tok_out})"
    )
