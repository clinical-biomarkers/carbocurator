"""N02 — PMC full-text retrieval and sentence indexing."""

from typing import Any, Dict

from langchain_core.messages import AIMessage

from carbocurator.state import AgentState
from carbocurator.console import _print_msg
from carbocurator.text.pmc import retrieve_pmc_fulltext
from carbocurator.text.corpus import index_corpus, count_chars_per_section


# Sections every PMC record carries even when the publisher deposits no full text. Anything
# outside this set is real article body.
_NON_BODY_SECTIONS = {"TITLE", "ABSTRACT", "LICENSE"}


def _has_article_body(section_lengths: Dict[str, Any]) -> bool:
    """True when the retrieved record contains at least one section of actual article body."""
    return any(
        name.upper() not in _NON_BODY_SECTIONS and (info or {}).get("char", 0) > 0
        for name, info in (section_lengths or {}).items()
    )


# N02 — Full Text Retrieval   # A little messy
def node_n02_retrieval(state: AgentState) -> AgentState:
    _print_msg("INFO", "Running N02: Full Text Retrieval")

    
    flags = state.get("flags", {})
    flags["text_mode"] = "abstract"
    flags["can_use_fulltext"] = False
    flags["has_pmcid"] = False
    
    # First check if PMCID exists; if not, fall back to abstract-only
    pmcid = state["ids"].get("pmcid", None)
    if pmcid and pmcid.isdigit():
        flags["has_pmcid"] = True
    else:
        return {"flags": flags}

    # PMCID exists. Initialize these agent state top-level keys
    corpus_raw = {}
    corpus_indexed = {}

    try:
        corpus_raw = retrieve_pmc_fulltext(str(pmcid))
        flags["fulltext_license"] = corpus_raw.get("License")

        # Index sentences from corpus_raw
        corpus_indexed = index_corpus(corpus_raw)

        ### Note TO DEVELOPER: Chunking is currently not supported but intended in future versions
        section_lengths = count_chars_per_section(corpus_indexed)
        total_chars = sum(v["char"] for v in section_lengths.values())

        # A successful fetch is NOT the same as having the full text. For an article PMC indexes
        # but does not host under an open licence, efetch returns a record with no <body> at all —
        # title, abstract and a licence statement only. Treating that as "fulltext" mislabelled
        # 88 of 493 articles in an earlier run (17.8%), and cost them yield: they were routed
        # through the full-text path (section filter + summariser over a three-section stub, with
        # the licence text mined as content) instead of the abstract path, and produced relations
        # at 35% versus 45% for articles correctly handled as abstract-only.
        if not _has_article_body(section_lengths):
            _print_msg("INFO", f"PMC{pmcid} has no article body (abstract-only record); using abstract mode")
            return {"flags": flags}

        flags["can_use_fulltext"] = True
        if total_chars > 300000: # threshold approximating the model input tokens limit
            flags["text_mode"] = "chunked"
        else:
            flags["text_mode"] = "fulltext"

    except Exception as e:
        # leave corpus as abstract-only
        new_messages = [AIMessage(content=f"Node_n02. ERROR: Full text retrieval (retriever/indexer) PMCID:{pmcid}. {e}")]
        return {"flags": flags, "messages": new_messages}
    
    node_n02_output = {
        "corpus_indexed": corpus_indexed,
        "flags": flags,
    }

    return node_n02_output
