"""Record/replay of every external call the pipeline makes, patched at the LIBRARY boundary.

Patched there (not inside the pipeline) so the same harness drives the code before and after the
refactor:

  * ``ChatOllama.invoke``          - LLM calls. Key = the exact request ChatOllama would send to the
                                     Ollama server (``_chat_params``: messages, model, think, format,
                                     options, extra kwargs), serialised WITHOUT sorting keys, so any
                                     change of prompt text, schema (incl. property order) or model
                                     parameter produces a different key.
  * ``requests.get``               - UniProt / Cellosaurus lookups.
  * ``Bio.Entrez.efetch/esearch``  - PMC full text / NCBI taxonomy.
  * ``Chroma.similarity_search``   - ontology semantic tier (key = collection, query, k).
  * ``Chroma.add_documents``       - never re-embeds during a golden run.
  * ``Chroma.__init__``            - scripted/replay never open the persisted store (it may have been
                                     written by another chromadb version); live opens it normally.

Modes
  ``scripted`` - a responder function produces every reply (no network, no GPU); all calls are recorded.
  ``live``     - real calls (needs Ollama + network); all calls are recorded.
  ``replay``   - replies come only from the cassette. A miss raises ``CassetteMiss`` (a BaseException,
                 so the pipeline's ``except Exception`` blocks cannot swallow it) and is listed in
                 ``Cassette.misses`` with the nearest recorded request for diagnosis.

The request ChatOllama builds depends on the installed langchain-ollama (1.1.0 adds ``logprobs`` and
``top_logprobs``; 1.0.1 does not), so a cassette is tied to the client library versions it was recorded
with. ``save`` stores them under ``libraries``; a miss report shows them next to the installed ones.
"""
from __future__ import annotations

import contextlib
import difflib
import hashlib
import inspect
import io
import json
from pathlib import Path
from importlib import metadata
from typing import Any, Callable, Dict, List, Optional

# Hosts that must fail fast in every mode without being recorded (graph diagram rendering).
_FAIL_FAST_HOSTS = ("mermaid.ink",)

# Distributions whose version can change the recorded request or the replayed run.
_TRACKED_LIBRARIES = ("langchain-ollama", "langchain-core", "ollama", "langgraph", "langchain-chroma")


def library_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for name in _TRACKED_LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


class CassetteMiss(BaseException):
    """Raised in replay mode when a request has no recorded reply."""


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _key(kind: str, request: Any) -> str:
    return kind + ":" + hashlib.sha256(_dump(request).encode("utf-8")).hexdigest()


class Cassette:
    def __init__(self, mode: str, path: Optional[Path] = None,
                 responder: Optional[Callable[[str, Any], Any]] = None):
        assert mode in ("scripted", "live", "replay"), mode
        self.mode = mode
        self.path = Path(path) if path else None
        self.responder = responder
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.order: List[str] = []
        self.misses: List[Dict[str, Any]] = []
        self.used: set = set()
        self.recorded_libraries: Optional[Dict[str, Optional[str]]] = None
        if mode == "replay":
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.entries = data["entries"]
            self.recorded_libraries = data.get("libraries")

    # ------------------------------------------------------------------ core
    def handle(self, kind: str, request: Any, live_call: Callable[[], Any],
               scripted_override: Optional[Any] = None) -> Any:
        key = _key(kind, request)
        if self.mode == "replay":
            if key not in self.entries:
                self.misses.append({"kind": kind, "request": request, "nearest": self._nearest(kind, request)})
                raise CassetteMiss(f"no recorded reply for {kind} request ({key})")
            self.used.add(key)
            return self.entries[key]["reply"]
        if self.mode == "scripted":
            reply = scripted_override if scripted_override is not None else self.responder(kind, request)
        else:
            reply = live_call()
        if key not in self.entries:
            self.order.append(key)
        self.entries[key] = {"kind": kind, "request": request, "reply": reply}
        return reply

    def save(self, path: Optional[Path] = None) -> None:
        path = Path(path or self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"mode_recorded": self.mode, "libraries": library_versions(),
                "entries": {k: self.entries[k] for k in self.order}}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")

    def _nearest(self, kind: str, request: Any) -> str:
        """Unified diff against the most similar recorded request of the same kind."""
        target = json.dumps(request, ensure_ascii=False, indent=1, default=str).splitlines()
        best, best_ratio = None, -1.0
        for entry in self.entries.values():
            if entry["kind"] != kind:
                continue
            cand = json.dumps(entry["request"], ensure_ascii=False, indent=1, default=str).splitlines()
            ratio = difflib.SequenceMatcher(None, cand, target, autojunk=False).quick_ratio()
            if ratio > best_ratio:
                best, best_ratio = cand, ratio
        if best is None:
            return "(no recorded request of this kind)"
        return "\n".join(difflib.unified_diff(best, target, "recorded", "requested", lineterm="", n=2))

    def report_misses(self) -> str:
        out = []
        for m in self.misses:
            out.append(f"--- MISS {m['kind']}\n{m['nearest'][:6000]}")
        if self.misses:
            out.append(self.library_report())
        return "\n".join(out)

    def library_report(self) -> str:
        """Recorded vs installed client library versions; a mismatch can explain a miss."""
        installed = library_versions()
        if self.recorded_libraries is None:
            return "libraries: not stored in this cassette; installed " + _dump(installed)
        differ = {k: {"recorded": self.recorded_libraries.get(k), "installed": v}
                  for k, v in installed.items() if self.recorded_libraries.get(k) != v}
        if not differ:
            return "libraries: same versions as the recording"
        return "libraries differ from the recording (may explain the misses): " + _dump(differ)


# ---------------------------------------------------------------------- reply objects
class _FakeResponse:
    def __init__(self, reply: Dict[str, Any]):
        self.status_code = reply["status_code"]
        self.text = reply["text"]

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"{self.status_code}")


def _raise_recorded(reply: Dict[str, Any]):
    exc_type = {"TypeError": TypeError, "ValueError": ValueError,
                "ConnectionError": ConnectionError}.get(reply["error_type"], RuntimeError)
    raise exc_type(reply["error_message"])


def _ai_message(reply: Dict[str, Any]):
    from langchain_core.messages import AIMessage
    if "error_type" in reply:
        _raise_recorded(reply)
    return AIMessage(
        content=reply["content"],
        additional_kwargs=reply.get("additional_kwargs") or {},
        response_metadata=reply.get("response_metadata") or {},
        usage_metadata=reply.get("usage_metadata"),
        tool_calls=reply.get("tool_calls") or [],
    )


# ---------------------------------------------------------------------- patching
@contextlib.contextmanager
def patched_io(cassette: Cassette):
    """Install all library-boundary patches for the duration of the block."""
    import requests
    import ollama
    from Bio import Entrez
    from langchain_core.documents import Document
    from langchain_ollama import ChatOllama
    from langchain_chroma import Chroma

    orig = {
        "invoke": ChatOllama.invoke, "get": requests.get,
        "efetch": Entrez.efetch, "esearch": Entrez.esearch,
        "sim": Chroma.similarity_search, "add": Chroma.add_documents, "init": Chroma.__init__,
    }
    chat_sig = inspect.signature(ollama.Client.chat)

    def fake_invoke(self, input, config=None, *, stop=None, **kwargs):
        messages = list(input)
        params = self._chat_params(messages, stop, **dict(kwargs))
        request = {k: v for k, v in params.items() if k != "stream"}

        def live():
            try:
                msg = orig["invoke"](self, input, config, stop=stop, **kwargs)
            except Exception as e:  # recorded so replay raises the same way
                return {"error_type": type(e).__name__, "error_message": str(e)}
            return {
                "content": msg.content,
                "additional_kwargs": dict(msg.additional_kwargs or {}),
                "response_metadata": dict(msg.response_metadata or {}),
                "usage_metadata": dict(msg.usage_metadata) if msg.usage_metadata else None,
                "tool_calls": list(msg.tool_calls or []),
            }

        override = None
        if cassette.mode == "scripted":
            # Reproduce the real client's argument check: ChatOllama forwards unknown bound kwargs
            # (e.g. temperature=0.7 on the truncation retry) straight into ollama.Client.chat.
            try:
                chat_sig.bind(None, **params)
            except TypeError as e:
                override = {"error_type": "TypeError", "error_message": str(e)}
        reply = cassette.handle("llm", request, live, scripted_override=override)
        return _ai_message(reply)

    def fake_get(url, params=None, **kwargs):
        if any(h in str(url) for h in _FAIL_FAST_HOSTS):
            raise requests.ConnectionError("network disabled in golden run")
        request = {"url": url, "params": params}

        def live():
            r = orig["get"](url, params=params, **kwargs)
            return {"status_code": r.status_code, "text": r.text}

        reply = cassette.handle("http", request, live)
        if "error_type" in reply:
            _raise_recorded(reply)
        return _FakeResponse(reply)

    def _entrez(fn_name):
        def fake(**kwargs):
            request = {"fn": fn_name, "kwargs": kwargs}

            def live():
                h = orig[fn_name](**kwargs)
                data = h.read()
                h.close()
                if isinstance(data, str):
                    data = data.encode("utf-8")
                return {"bytes_utf8": data.decode("utf-8")}

            reply = cassette.handle("entrez", request, live)
            if "error_type" in reply:
                _raise_recorded(reply)
            return io.BytesIO(reply["bytes_utf8"].encode("utf-8"))
        return fake

    def fake_sim(self, query, k=4, filter=None, **kwargs):
        request = {"collection": self._collection_name, "query": query, "k": k}

        def live():
            docs = orig["sim"](self, query, k=k, filter=filter, **kwargs)
            return {"entries": [d.page_content for d in docs]}

        reply = cassette.handle("semantic", request, live)
        return [Document(page_content=e) for e in reply["entries"]]

    def fake_add(self, documents, **kwargs):
        if cassette.mode == "live":
            return orig["add"](self, documents, **kwargs)
        raise RuntimeError("golden run refused to build a vector store; build it with a normal run first")

    def fake_init(self, collection_name="langchain", embedding_function=None, *args, **kwargs):
        self._collection_name = collection_name
        self._embedding_function = embedding_function

    ChatOllama.invoke = fake_invoke
    if cassette.mode != "live":
        Chroma.__init__ = fake_init
    requests.get = fake_get
    Entrez.efetch = _entrez("efetch")
    Entrez.esearch = _entrez("esearch")
    Chroma.similarity_search = fake_sim
    Chroma.add_documents = fake_add
    try:
        yield cassette
    finally:
        ChatOllama.invoke = orig["invoke"]
        requests.get = orig["get"]
        Entrez.efetch = orig["efetch"]
        Entrez.esearch = orig["esearch"]
        Chroma.similarity_search = orig["sim"]
        Chroma.add_documents = orig["add"]
        Chroma.__init__ = orig["init"]
