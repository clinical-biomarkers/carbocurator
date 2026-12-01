"""Model access layer, usable on its own (imports nothing else from carbocurator).

    from carbocurator.llm import ChatClient, extract_json
    client = ChatClient.from_config(config_dict, "reasoning_model").with_schema(my_json_schema)
    res = client.invoke([SystemMessage(...), HumanMessage(...)], node="my_step")
    data = extract_json(res.output)

Config dict layout (config.yaml): ``ollama_models.<key>`` model name, ``ollama_params.<key>``
constructor params, optional ``llm: {provider: ollama, max_retries: 0, timeout_seconds: null}``.
"""
from carbocurator.llm.client import ChatClient, LLMResult
from carbocurator.llm.metadata import InvocationMetadata, log_invocation_metadata, metadata_from_response
from carbocurator.llm.parse import EmptyResponseError, extract_json
from carbocurator.llm.providers import build_chat_model, build_chat_ollama, build_ollama_embeddings
from carbocurator.llm.usage import DEFAULT_METER, UsageMeter

__all__ = [
    "ChatClient", "LLMResult", "InvocationMetadata", "log_invocation_metadata", "metadata_from_response",
    "EmptyResponseError", "extract_json", "build_chat_model", "build_chat_ollama", "build_ollama_embeddings",
    "DEFAULT_METER", "UsageMeter",
]
