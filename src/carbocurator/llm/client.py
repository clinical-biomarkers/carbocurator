"""ChatClient: the one way a model is called.

Handles, in one place: schema-constrained output (``with_schema`` binds the grammar), the call itself,
the truncation retry, optional error retries, metadata/usage extraction, the console summary, and
token accounting. Parsing the reply into JSON is ``carbocurator.llm.extract_json``.

Defaults reproduce the curation pipeline exactly: no error retries, the client's default timeout,
and one truncation retry with ``temperature=0.7`` that is kept only when it returns a longer,
error-free reply.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from carbocurator.llm._console import print_msg
from carbocurator.llm.metadata import InvocationMetadata, log_invocation_metadata, metadata_from_response
from carbocurator.llm.providers import build_chat_model
from carbocurator.llm.usage import UsageMeter, DEFAULT_METER


@dataclass
class LLMResult:
    """One model call (after the truncation retry, if any)."""
    reasoning: str = ""                       # reasoning channel ("" when absent)
    output: Optional[str] = None              # final channel, stripped
    error: Optional[str] = None               # invocation error text, if the call failed
    tool_calls: Optional[List[Dict[str, Any]]] = None
    metadata: Optional[Dict[str, Any]] = None  # provider response_metadata, as returned
    truncated: bool = False                   # done_reason == "length"
    usage: Optional[InvocationMetadata] = None

    def as_dict(self) -> Dict[str, Any]:
        """The dict shape the pipeline has always passed around."""
        return {"reasoning": self.reasoning, "output": self.output, "error": self.error,
                "tool_calls": self.tool_calls, "metadata": self.metadata, "truncated": self.truncated}


@dataclass
class ChatClient:
    """A chat model plus call policy. Immutable-ish: ``with_schema`` returns a new client."""
    model: Any
    max_retries: int = 0                       # retries on invocation errors (0 = pipeline behaviour)
    truncation_retry_temperature: Optional[float] = 0.7   # None disables the truncation retry
    meter: UsageMeter = field(default_factory=lambda: DEFAULT_METER)

    @classmethod
    def from_config(cls, config_data: Dict[str, Any], model_key: str) -> "ChatClient":
        """Client for `model_key`; optional `llm:` block keys: provider, max_retries, timeout_seconds."""
        llm_cfg = config_data.get("llm") or {}
        model = build_chat_model(config_data, model_key, timeout_seconds=llm_cfg.get("timeout_seconds"))
        return cls(model=model, max_retries=int(llm_cfg.get("max_retries", 0) or 0))

    def with_schema(self, schema: Any) -> "ChatClient":
        """Client whose replies are grammar-constrained to `schema` (a JSON schema dict or "json")."""
        return ChatClient(self.model.bind(format=schema), self.max_retries,
                          self.truncation_retry_temperature, self.meter)

    # ------------------------------------------------------------------ calls
    def _runnable(self, model: Any) -> Any:
        if self.max_retries > 0:
            return model.with_retry(stop_after_attempt=self.max_retries + 1)
        return model

    def _invoke_once(self, payload: Sequence[Any], model: Any, node: str) -> LLMResult:
        res = LLMResult()
        try:
            raw_resp = self._runnable(model).invoke(list(payload))
            try:
                resp_content = raw_resp.content
                reasoning = None
                if hasattr(raw_resp, "additional_kwargs") and isinstance(raw_resp.additional_kwargs, dict):
                    reasoning = raw_resp.additional_kwargs.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning.strip():
                    res.reasoning = reasoning.strip()

                res.output = resp_content.strip() if isinstance(resp_content, str) else ""

                if hasattr(raw_resp, "tool_calls") and raw_resp.tool_calls is not None:
                    res.tool_calls = raw_resp.tool_calls

                res.metadata = raw_resp.response_metadata

                inv_meta = metadata_from_response(raw_resp)
                log_invocation_metadata(inv_meta)
                res.usage = inv_meta
                self.meter.record(node, inv_meta)

                if inv_meta.done_reason == "length":
                    res.truncated = True

            except Exception as e:
                res.error = f"Response has no content. Error message: {e}"
        except Exception as e:
            res.error = f"Model cannot be invoked. Error message: {e}"
        return res

    def invoke(self, messages: Sequence[Any], *, node: str = "?") -> LLMResult:
        """Call the model with `messages` (LangChain messages); never raises for model errors."""
        res = self._invoke_once(messages, self.model, node)

        if res.truncated and not res.error and self.truncation_retry_temperature is not None:
            temp = self.truncation_retry_temperature
            print_msg("WARN", f"[{node}] Response truncated (hit num_predict). Retrying with temperature={temp}")
            try:
                retry_model = self.model.bind(temperature=temp) if hasattr(self.model, "bind") else self.model
                retry = self._invoke_once(messages, retry_model, node)

                # Use retry if it produced more output and wasn't also truncated
                first_len = len(res.output or "")
                retry_len = len(retry.output or "")
                if not retry.error and retry_len > first_len:
                    print_msg("INFO", f"[{node}] Retry produced longer output ({retry_len} vs {first_len} chars). Using retry.")
                    res = retry
                else:
                    print_msg("INFO", f"[{node}] Retry did not improve. Using original truncated response.")
            except Exception as e:
                print_msg("WARN", f"[{node}] Truncation retry failed: {e}. Using original response.")
        return res
