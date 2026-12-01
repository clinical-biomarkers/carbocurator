"""Run the pipeline over a fixture JSONL into a scratch output directory.

The driver is the only part of the harness that knows how the pipeline is laid out. It must be
updated (and only it) when the package layout changes; the cassette and expected outputs never are.
"""
from __future__ import annotations

import hashlib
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
    """Process every line of `input_path` with the production loop, writing batch files into `out_dir`."""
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
