"""Run the pipeline over a fixture JSONL into a scratch output directory.

The driver is the only part of the harness that knows how the pipeline is laid out. It must be
updated (and only it) when the package layout changes; the cassette and expected outputs never are.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Callable, Optional

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO / "data" / "workspace"
_TERM_STORES = {
    "bgsl_terms.txt": "bgsl_vectorstore",
    "disease_ontology_v2.txt": "doid_vectorstore",
    "uberon_terms.txt": "uberon_vectorstore",
    "go_complex_terms.txt": "go_complex_vectorstore",
}

# Set by the driver before each article so a scripted responder knows which article it is answering.
CURRENT: dict = {}


def check_vectorstores() -> Optional[str]:
    """Reason the golden run cannot start safely, or None.

    The ontology module rebuilds (and first deletes) a store that is missing or stale. A golden run
    must never trigger that, so it refuses to start instead.
    """
    for term_file, store in _TERM_STORES.items():
        persist = WORKSPACE / store
        if not persist.is_dir() or not any(persist.iterdir()):
            return f"vector store {persist} missing; run the pipeline once normally to build it"
        stamp = persist / ".source_sha256"
        if stamp.exists():
            digest = hashlib.sha256((WORKSPACE / term_file).read_bytes()).hexdigest()
            if stamp.read_text(encoding="utf-8").strip() != digest:
                return f"vector store {persist} is stale for {term_file}"
    return None


def run_fixture(input_path: Path, out_dir: Path, on_article: Optional[Callable[[dict], None]] = None) -> None:
    """Process every line of `input_path` with the production loop, writing batch files into `out_dir`.

    Works on both layouts: the refactored package (src/carbocurator) and the baseline commit e0c4678
    (src/agent), so the same harness can record on the baseline and replay on main.
    """
    if not (REPO / "src" / "carbocurator" / "cli.py").exists():
        return _run_baseline_layout(input_path, out_dir, on_article)
    src = REPO / "src"   # as tests/conftest.py does, so `python -m tests.golden.record` works on main
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from carbocurator import cli

    original = cli.build_agent_state_from_input_obj

    def note_article(obj, *args, **kwargs):
        CURRENT.clear()
        CURRENT.update(obj)
        if on_article:
            on_article(obj)
        return original(obj, *args, **kwargs)

    cli.build_agent_state_from_input_obj = note_article
    _reset_ontology_caches()
    try:
        cli.run_corpus(input_path, out_dir)
    finally:
        cli.build_agent_state_from_input_obj = original
        _reset_ontology_caches()   # the run may have cached patched (fake) vector stores


def _reset_ontology_caches() -> None:
    from carbocurator import ontology
    for cache in (ontology._vectorstores, ontology._exact_dicts, ontology._id_indexes):
        cache.clear()
    ontology._embeddings = None


def _run_baseline_layout(input_path: Path, out_dir: Path, on_article) -> None:
    """The pre-refactor layout: flat modules in src/agent, run loop under graph.py's __main__."""
    import json
    import sys

    src = REPO / "src" / "agent"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import graph as g  # import-time side effects of the baseline: config, models, diagram attempt
    from utils import (line_hash_check, validate_schema, build_agent_state_from_input_obj,
                       update_curated_status)
    from schemas import INPUT_SCHEMA

    out_dir.mkdir(parents=True, exist_ok=True)
    g.curation_dir = out_dir                     # the baseline's exporter (N08 there, N07 on main) writes here
    list_path = out_dir / "curated_list.jsonl"
    list_path.touch(exist_ok=True)

    # Mirrors the `if __name__ == "__main__"` loop of src/agent/graph.py at e0c4678.
    with open(input_path, "r", encoding="utf-8") as inputf:
        for current_line, line in enumerate(inputf, start=1):
            input_json = json.loads(line)
            registration = line_hash_check(line, list_path, inputs=input_json)
            record = registration.get("record", {})
            ingest_hash = registration.get("ingest_hash", "")
            article_index = registration.get("record_index", current_line - 1)
            processing_id = record.get("processing_id", input_json.get("processing_id", f"line-{current_line}"))
            pmid = record.get("pmid", input_json.get("pmid", "unknown"))
            if registration.get("action", "process") == "skip":
                continue
            if validate_schema(input_json, INPUT_SCHEMA) != "valid":
                update_curated_status(processing_id, pmid, list_path, "error", ingest_hash=ingest_hash)
                continue
            CURRENT.clear()
            CURRENT.update(input_json)
            if on_article:
                on_article(input_json)
            state = build_agent_state_from_input_obj(input_json, ingest_hash=ingest_hash,
                                                     article_index=article_index)
            try:
                for _ in g.app.stream(state, stream_mode="updates"):
                    pass
                update_curated_status(processing_id, pmid, list_path, "completed", ingest_hash=ingest_hash)
            except Exception:
                import traceback
                traceback.print_exc()
                update_curated_status(processing_id, pmid, list_path, "error", ingest_hash=ingest_hash)
