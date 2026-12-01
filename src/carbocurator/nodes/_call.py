"""The single LLM call path used by every node: invoke, one truncation retry, parse, log."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage, BaseMessage

from carbocurator.adapters.ollama import OllamaInvocationMetadata, _extract_json, log_invocation_metadata
from carbocurator.console import _print_msg
from carbocurator.text.normalize import normalize_parsed_strings


def _build_invocation_metadata(raw_resp: Any) -> OllamaInvocationMetadata:
    """Extract OllamaInvocationMetadata from a raw ChatOllama response."""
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

    return OllamaInvocationMetadata(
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


def _invoke_once(
    payload: List[BaseMessage],
    model: Any,
) -> Dict[str, Any]:
    """Single LLM invocation returning a normalized resp dict."""
    resp: Dict[str, Any] = {
        "reasoning": "", "output": None, "error": None,
        "tool_calls": None, "metadata": None, "truncated": False,
    }
    try:
        raw_resp = model.invoke(payload)
        try:
            resp_content = raw_resp.content
            reasoning = None
            if hasattr(raw_resp, "additional_kwargs") and isinstance(raw_resp.additional_kwargs, dict):
                reasoning = raw_resp.additional_kwargs.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                resp["reasoning"] = reasoning.strip()

            resp["output"] = resp_content.strip() if isinstance(resp_content, str) else ""

            if hasattr(raw_resp, "tool_calls") and raw_resp.tool_calls is not None:
                resp["tool_calls"] = raw_resp.tool_calls

            resp["metadata"] = raw_resp.response_metadata

            inv_meta = _build_invocation_metadata(raw_resp)
            log_invocation_metadata(inv_meta)

            if inv_meta.done_reason == "length":
                resp["truncated"] = True

        except Exception as e:
            resp["error"] = f"Response has no content. Error message: {e}"
    except Exception as e:
        resp["error"] = f"Model cannot be invoked. Error message: {e}"
    return resp


def invoke_and_parse(
    sm: Optional[BaseMessage],
    hm: Optional[BaseMessage],
    model: Any,
    *,
    node_id: str = "?",
    expect_json: bool = True,
) -> Tuple[Dict[str, Any], List[BaseMessage], List[BaseMessage], Any, Dict[str, Any]]:
    """Invoke LLM, log metadata, parse JSON — replaces the 4-line boilerplate.

    If the response is truncated (done_reason == "length"), retries once with
    temperature=0.7 and uses whichever attempt yielded valid JSON.

    Returns
    -------
    (resp, new_messages, new_reasonings, output_json, llm_log)
    """
    payload = [m for m in (sm, hm) if m is not None]

    resp = _invoke_once(payload, model)

    # Truncation retry: re-invoke with temperature=0.7
    if resp["truncated"] and not resp.get("error"):
        _print_msg("WARN", f"[{node_id}] Response truncated (hit num_predict). Retrying with temperature=0.7")
        try:
            retry_model = model.bind(temperature=0.7) if hasattr(model, "bind") else model
            retry_resp = _invoke_once(payload, retry_model)

            # Use retry if it produced more output and wasn't also truncated
            first_len = len(resp.get("output") or "")
            retry_len = len(retry_resp.get("output") or "")
            if not retry_resp.get("error") and retry_len > first_len:
                _print_msg("INFO", f"[{node_id}] Retry produced longer output ({retry_len} vs {first_len} chars). Using retry.")
                resp = retry_resp
            else:
                _print_msg("INFO", f"[{node_id}] Retry did not improve. Using original truncated response.")
        except Exception as e:
            _print_msg("WARN", f"[{node_id}] Truncation retry failed: {e}. Using original response.")

    # Parse into LangGraph messages + JSON
    new_messages: List[BaseMessage] = []
    new_reasonings: List[BaseMessage] = []
    output_json: Any = {}

    if resp.get("reasoning"):
        new_reasonings.append(AIMessage(content=f"Node_{node_id}. {resp['reasoning']}"))
    if resp.get("error"):
        new_messages.append(AIMessage(content=f"Node_{node_id}. ERROR: Model invocation. {resp['error']}"))
    if resp["truncated"]:
        new_messages.append(AIMessage(content=f"Node_{node_id}. WARN: Response may be truncated (done_reason=length)."))

    if resp.get("output") and expect_json:
        raw_output = resp["output"].strip()
        try:
            output_json = _extract_json(raw_output)
            # Normalize AFTER parsing so typographic quotes never corrupt the JSON envelope.
            output_json = normalize_parsed_strings(output_json)
        except Exception as exc:
            new_messages.append(
                AIMessage(content=f"Node_{node_id}. ERROR: LLM output is not valid JSON. {exc}")
            )
            output_json = {}
    elif not resp.get("output"):
        # Only an error when parseable content was actually required. Free-text callers
        # (expect_json=False, i.e. the describe step) handle an empty final channel via the
        # reasoning fallback, so an empty output there is not an error.
        if expect_json and not resp.get("error"):
            new_messages.append(AIMessage(content=f"Node_{node_id}. ERROR: Empty LLM content output."))

    llm_log: Dict[str, Any] = {
        "node": node_id,
        "tool_calls": resp.get("tool_calls"),
        "metadata": resp.get("metadata"),
        "truncated": resp["truncated"],
    }

    return resp, new_messages, new_reasonings, output_json, llm_log
