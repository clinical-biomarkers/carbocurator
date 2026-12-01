"""Per-call timing and token metadata, and the three-line console summary printed after each call."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(slots=True)
class InvocationMetadata:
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


# Name used before the llm/ package existed.
OllamaInvocationMetadata = InvocationMetadata


def metadata_from_response(raw_resp: Any) -> InvocationMetadata:
    """Extract InvocationMetadata from a raw chat-model response (Ollama metadata layout)."""
    _NS = 1_000_000_000.0
    response_metadata = dict(getattr(raw_resp, "response_metadata", {}) or {})
    usage_metadata = dict(getattr(raw_resp, "usage_metadata", {}) or {})

    def _ns(v: Any) -> float | None:
        return float(v) / _NS if isinstance(v, (int, float)) else None

    total_s = _ns(response_metadata.get("total_duration"))
    load_s = _ns(response_metadata.get("load_duration"))
    prompt_eval_s = _ns(response_metadata.get("prompt_eval_duration"))
    eval_s = _ns(response_metadata.get("eval_duration"))

    thinking_s: float | None = None
    if all(v is not None for v in (total_s, load_s, prompt_eval_s, eval_s)):
        thinking_s = max(0.0, total_s - load_s - prompt_eval_s - eval_s)

    input_tokens = usage_metadata.get("input_tokens")
    output_tokens = usage_metadata.get("output_tokens")
    total_tokens = usage_metadata.get("total_tokens")
    if total_tokens is None and isinstance(input_tokens, int) and isinstance(output_tokens, int):
        total_tokens = input_tokens + output_tokens

    additional_kwargs = dict(getattr(raw_resp, "additional_kwargs", {}) or {})
    reasoning_content = additional_kwargs.get("reasoning_content")

    thinking_tokens: int | None = None
    thinking_tokens_estimated = False
    output_token_details = usage_metadata.get("output_token_details") or {}
    exact_thinking = output_token_details.get("reasoning")
    if isinstance(exact_thinking, int):
        thinking_tokens = exact_thinking
    elif isinstance(reasoning_content, str) and reasoning_content:
        thinking_tokens = max(1, len(reasoning_content) // 4)
        thinking_tokens_estimated = True

    return InvocationMetadata(
        model=response_metadata.get("model"),
        created_at=response_metadata.get("created_at"),
        done_reason=response_metadata.get("done_reason"),
        done=response_metadata.get("done"),
        total_duration_seconds=total_s,
        load_duration_seconds=load_s,
        prompt_eval_duration_seconds=prompt_eval_s,
        thinking_duration_seconds=thinking_s,
        eval_duration_seconds=eval_s,
        input_tokens=input_tokens if isinstance(input_tokens, int) else None,
        thinking_tokens=thinking_tokens,
        thinking_tokens_estimated=thinking_tokens_estimated,
        output_tokens=output_tokens if isinstance(output_tokens, int) else None,
        total_tokens=total_tokens if isinstance(total_tokens, int) else None,
        raw_response_metadata=response_metadata,
        raw_usage_metadata=usage_metadata,
    )


def log_invocation_metadata(metadata: InvocationMetadata) -> None:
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
