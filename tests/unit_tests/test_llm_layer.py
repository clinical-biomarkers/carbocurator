"""carbocurator.llm must be usable without the pipeline, and must call models exactly as before."""
import ast
import subprocess
import sys
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from carbocurator.llm import ChatClient, UsageMeter, extract_json
from carbocurator.llm.providers import _build_chat_kwargs

LLM_DIR = Path(__file__).resolve().parents[2] / "src" / "carbocurator" / "llm"


def test_llm_package_imports_nothing_else_from_carbocurator():
    for py in LLM_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(py.read_text())):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("carbocurator"):
                assert node.module.startswith("carbocurator.llm"), (py.name, node.module)


def test_importing_llm_does_not_load_the_pipeline():
    code = ("import sys; import carbocurator.llm; "
            "bad=[m for m in sys.modules if m.startswith('carbocurator.') and not m.startswith('carbocurator.llm')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    src = str(LLM_DIR.parents[1])
    r = subprocess.run([sys.executable, "-c", code], env={"PYTHONPATH": src, "PATH": ""}, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_chat_kwargs_merge_config_params_and_drop_nones():
    cfg = {"ollama_models": {"m": "gpt-oss:20b"},
           "ollama_params": {"m": {"temperature": 0.2, "seed": 2026, "top_k": None, "extra": {}}}}
    assert _build_chat_kwargs(cfg, "m", None, None) == {
        "model": "gpt-oss:20b", "temperature": 0.2, "seed": 2026, "extra": {}}


class _FakeModel:
    """Minimal Runnable stand-in: records binds and returns scripted replies."""
    def __init__(self, replies, bound=None):
        self.replies, self.bound, self.calls = replies, bound or {}, []

    def bind(self, **kw):
        m = _FakeModel(self.replies, {**self.bound, **kw})
        m.calls = self.calls
        return m

    def invoke(self, payload):
        self.calls.append((dict(self.bound), payload))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _reply(content, done_reason="stop", reasoning=None):
    return AIMessage(content=content, additional_kwargs={"reasoning_content": reasoning} if reasoning else {},
                     response_metadata={"model": "m", "done_reason": done_reason},
                     usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})


def test_with_schema_binds_format_and_invoke_returns_result():
    model = _FakeModel([_reply(' {"a": 1} ', reasoning=" why ")])
    meter = UsageMeter()
    client = ChatClient(model, meter=meter).with_schema({"type": "object"})
    res = client.invoke([SystemMessage("s"), HumanMessage("h")], node="n")
    assert model.calls[0][0] == {"format": {"type": "object"}}
    assert (res.output, res.reasoning, res.truncated, res.error) == ('{"a": 1}', "why", False, None)
    assert extract_json(res.output) == {"a": 1}
    assert meter.total().total_tokens == 15 and meter.by_node["n"].calls == 1


def test_truncation_retry_keeps_longer_reply_only():
    model = _FakeModel([_reply("short", "length"), _reply("much longer reply")])
    res = ChatClient(model).invoke([HumanMessage("h")], node="n")
    assert model.calls[1][0] == {"temperature": 0.7} and res.output == "much longer reply"

    model = _FakeModel([_reply("short", "length"), TypeError("unexpected keyword 'temperature'")])
    res = ChatClient(model).invoke([HumanMessage("h")], node="n")
    assert res.output == "short" and res.truncated and res.error is None


def test_invocation_error_is_reported_not_raised():
    res = ChatClient(_FakeModel([RuntimeError("down")])).invoke([HumanMessage("h")], node="n")
    assert res.error == "Model cannot be invoked. Error message: down" and res.output is None
