"""Pipeline adapter over carbocurator.llm: every node calls the model through invoke_and_parse."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage, BaseMessage

from carbocurator.llm import ChatClient, extract_json
from carbocurator.text.normalize import normalize_parsed_strings


def invoke_and_parse(
    sm: Optional[BaseMessage],
    hm: Optional[BaseMessage],
    model: ChatClient,
    *,
    node_id: str = "?",
    expect_json: bool = True,
) -> Tuple[Dict[str, Any], List[BaseMessage], List[BaseMessage], Any, Dict[str, Any]]:
    """Call `model` (a carbocurator.llm.ChatClient) and turn the reply into pipeline state pieces.

    The call itself (incl. the one truncation retry) happens in ChatClient.invoke; this adds the
    pipeline's message texts, JSON parsing + string normalisation, and the llm_logs record.

    Returns
    -------
    (resp, new_messages, new_reasonings, output_json, llm_log)
    """
    payload = [m for m in (sm, hm) if m is not None]

    resp = model.invoke(payload, node=node_id).as_dict()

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
            output_json = extract_json(raw_output)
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
