"""The CarboCurator graph: every node and edge, in the order an article travels.

One article = one run of this graph (cli.run_corpus loops over the corpus).

    START
      N01_AbstractScreener ......... title+abstract -> screening decision, needs_fulltext
        |-- IRRELEVANT ...........-> N08_Exporter   (also "IRRELEVANT (overridden)" by journal list)
        |-- RELEVANT, abstract ok .-> N03a_AbstractOnlyNER
        '-- RELEVANT, needs full text -> N02_FullTextRetrieval
      N02_FullTextRetrieval ........ PMC JATS -> corpus_indexed (sentence index), text_mode
        |-- has article body .....-> N03_FullTextNER
        '-- no PMCID / no body ...-> N03a_AbstractOnlyNER
      N03_FullTextNER .............. section filter + summaries + NER -> candidates.entities
      N03a_AbstractOnlyNER ......... NER on title+abstract -> candidates.entities, corpus_indexed
      N04_FullTextRE / N04a_AbstractOnlyRE
                                     role-ID -> per-role describe -> per-role structure -> merge
        |-- relations found ......-> N05_OntologyMapper
        '-- none .................-> N08_Exporter
      N05_OntologyMapper ........... bGSL / DOID / UBERON+CL+Cellosaurus / NCBITaxon / UniProt+GO
      N06_ValidateRefine ........... one validator call per relation: keep / fix / split / reject; dedup
      N08_Exporter ................. append to the batch JSONL files in the run directory
    END

State keys and which node writes each: see carbocurator.state.AgentState.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from langgraph.graph import StateGraph, START, END

from carbocurator.console import _print_msg
from carbocurator.state import AgentState
from carbocurator.nodes.screening import node_n01_screener
from carbocurator.nodes.retrieval import node_n02_retrieval
from carbocurator.nodes.ner import node_n03_fulltext_ner, node_n03a_abstract_ner
from carbocurator.nodes.relations import node_n04_fulltext_re, node_n04a_abstract_re
from carbocurator.nodes.mapping import node_n05_mapper
from carbocurator.nodes.validation import node_n06_validate_refine
from carbocurator.nodes.export import node_n08_exporter


# -----------------------------------------------------------------------------
# Routers
# -----------------------------------------------------------------------------

def _relations_found(relations: Optional[Sequence[Dict[str, Any]]]) -> bool:
    return bool(relations) and len(relations) > 0

def cond_after_screener(state: AgentState) -> str:
    scr = state.get("screening", {}) or {}
    decision = scr.get("decision", "IRRELEVANT")
    needs_fulltext = bool(scr.get("flags", {}).get("needs_fulltext"))
    if decision.startswith("IRRELEVANT"): # There is also "IRRELEVANT (overridden)"
        return "DISCARD"
    return "FULLTEXT" if needs_fulltext else "ABSTRACT_ONLY"

def cond_after_retrieval(state: AgentState) -> str:
    mode = state.get("flags", {}).get("text_mode", "abstract")
    return "SUCCESS" if mode in ("fulltext", "chunked") else "FALLBACK"

def cond_after_re(state: AgentState) -> str:
    rels = state.get("candidates", {}).get("relations", [])
    return "HAVE" if _relations_found(rels) else "NONE"


# -----------------------------------------------------------------------------
# Wiring
# -----------------------------------------------------------------------------

def build_graph(curation_dir: Path):
    """Compile the graph; N08 appends its batch files to `curation_dir`."""

    def node_n08_exporter_to_run_dir(state: AgentState) -> AgentState:
        return node_n08_exporter(state, curation_dir)

    graph = StateGraph(AgentState)

    # Nodes
    graph.add_node("N01_AbstractScreener", node_n01_screener)
    graph.add_node("N02_FullTextRetrieval", node_n02_retrieval)
    graph.add_node("N03_FullTextNER", node_n03_fulltext_ner)
    graph.add_node("N03a_AbstractOnlyNER", node_n03a_abstract_ner)
    graph.add_node("N04_FullTextRE", node_n04_fulltext_re)
    graph.add_node("N04a_AbstractOnlyRE", node_n04a_abstract_re)
    graph.add_node("N05_OntologyMapper", node_n05_mapper)
    graph.add_node("N06_ValidateRefine", node_n06_validate_refine)
    graph.add_node("N08_Exporter", node_n08_exporter_to_run_dir)

    # Edges per plan
    graph.add_edge(START, "N01_AbstractScreener")

    graph.add_conditional_edges(
        "N01_AbstractScreener",
        cond_after_screener,
        {
            "DISCARD": "N08_Exporter",         # log then end
            "FULLTEXT": "N02_FullTextRetrieval",
            "ABSTRACT_ONLY": "N03a_AbstractOnlyNER",
        },
    )

    graph.add_conditional_edges(
        "N02_FullTextRetrieval",
        cond_after_retrieval,
        {
            "SUCCESS": "N03_FullTextNER",
            "FALLBACK": "N03a_AbstractOnlyNER",
        },
    )

    graph.add_edge("N03_FullTextNER", "N04_FullTextRE")
    graph.add_edge("N03a_AbstractOnlyNER", "N04a_AbstractOnlyRE")

    graph.add_conditional_edges(
        "N04_FullTextRE",
        cond_after_re,
        {
            "HAVE": "N05_OntologyMapper",
            "NONE": "N08_Exporter",  # end if no relations
        },
    )

    graph.add_conditional_edges(
        "N04a_AbstractOnlyRE",
        cond_after_re,
        {
            "HAVE": "N05_OntologyMapper",
            "NONE": "N08_Exporter",
        },
    )

    graph.add_edge("N05_OntologyMapper", "N06_ValidateRefine")

    graph.add_edge("N06_ValidateRefine", "N08_Exporter")

    graph.add_edge("N08_Exporter", END)

    return graph.compile()


def draw_graph(path: Path) -> None:
    """Render the Mermaid diagram (uses the mermaid.ink web API)."""
    app = build_graph(Path("."))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(app.get_graph().draw_mermaid_png())
        print(f"Graph diagram saved to {path}")
    except Exception as e:
        _print_msg("WARN", f"Could not render graph diagram: {e}")
