# graph.py — LangGraph pipeline

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import json

from langgraph.graph import StateGraph, START, END

from carbocurator.config import input_path, curation_dir, list_path
from carbocurator.state import AgentState
from carbocurator.schemas import INPUT_SCHEMA
from carbocurator.registry import line_hash_check, validate_schema, update_curated_status
from carbocurator.state import build_agent_state_from_input_obj
from carbocurator.console import _print_msg
from carbocurator.nodes.screening import node_n01_screener
from carbocurator.nodes.retrieval import node_n02_retrieval
from carbocurator.nodes.ner import node_n03_fulltext_ner, node_n03a_abstract_ner
from carbocurator.nodes.relations import node_n04_fulltext_re, node_n04a_abstract_re
from carbocurator.nodes.mapping import node_n05_mapper
from carbocurator.nodes.validation import node_n06_validate_refine
from carbocurator.nodes.export import node_n08_exporter

# -----------------------------------------------------------------------------
# Conditional Edges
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
# Build Graph
# -----------------------------------------------------------------------------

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
graph.add_node("N08_Exporter", node_n08_exporter)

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

# Compile
app = graph.compile()

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

DOC_DIR = Path(__file__).parents[2] / "doc"

def save_graph_png():
    # Diagram rendering needs network/graphviz; never let it crash the pipeline import.
    try:
        DOC_DIR.mkdir(parents=True, exist_ok=True)
        diagram_path = DOC_DIR / "graph_diagram.png"
        diagram_path.write_bytes(app.get_graph().draw_mermaid_png())
        print(f"Graph diagram saved to {diagram_path}")
    except Exception as e:
        _print_msg("WARN", f"Could not render graph diagram: {e}")

save_graph_png()

# -----------------------------------------------------------------------------
# MAIN (production harness with resume capability)
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    processed_count = 0
    error_count = 0

    # Count total articles in input file
    total_articles = 0
    with open(input_path, "r", encoding="utf-8") as inputf:
        total_articles = sum(1 for _ in inputf)

    print("Biomarker Curation Agent (pre-release version)")
    print(f"{'='*80}")
    print(f"Input path:  {input_path}")
    print(f"Output dir: {curation_dir}")
    print(f"Records in queue: {total_articles}")
    print("Note: To rerun from a specific record: delete lines in <output dir>/curated_list.jsonl")
    print(f"{'='*80}")

    try:
        list_path.parent.mkdir(parents=True, exist_ok=True)
        list_path.touch(exist_ok=True)

        with open(input_path, "r", encoding="utf-8") as inputf:
            for current_line, line in enumerate(inputf, start=1):
                print(f"\n{'─'*80}")
                print(f"- Processing record idx={current_line}")

                try:
                    input_json = json.loads(line)
                except json.JSONDecodeError as e:
                    _print_msg("ERROR", f"[ERROR] Line {current_line}: Invalid JSON - {e}")
                    error_count += 1
                    continue

                try:
                    registration = line_hash_check(line, list_path, inputs=input_json)
                except Exception as e:
                    _print_msg("ERROR", f"[ERROR] Line {current_line}: Unable to register curated entry - {e}")
                    import traceback
                    traceback.print_exc()
                    error_count += 1
                    continue

                action = registration.get("action", "process")
                record = registration.get("record", {})
                ingest_hash = registration.get("ingest_hash", "")
                article_index = registration.get("record_index", current_line - 1)
                article_number = article_index + 1
                processing_id = record.get("processing_id", input_json.get("processing_id", f"line-{current_line}"))
                pmid = record.get("pmid", input_json.get("pmid", "unknown"))

                if action == "skip":
                    _print_msg("INFO", f"[SKIP] PMID {pmid} already processed with matching content (article #{article_number}).")
                    processed_count += 1
                    continue

                # Validate schema before running the agent
                check2 = validate_schema(input_json, INPUT_SCHEMA)
                if check2 != "valid":
                    _print_msg("ERROR", f"[ERROR] Line {current_line}: Invalid schema - {check2}")
                    update_curated_status(processing_id, pmid, list_path, "error", ingest_hash=ingest_hash)
                    error_count += 1
                    continue

                _print_msg("INFO", f"Processing {processing_id} PMID:{pmid} ({article_number}/{total_articles})")

                agent_state = build_agent_state_from_input_obj(
                    input_json,
                    ingest_hash=ingest_hash,
                    article_index=article_index,
                )

                try:
                    final_state = None
                    for s in app.stream(agent_state, stream_mode="updates"): # eval: "values", "updates", "debug"
                        #print(s)
                        pass
                        
                    _print_msg("INFO", f"Completed processing {processing_id} PMID:{pmid}")
                    processed_count += 1
                    update_curated_status(processing_id, pmid, list_path, "completed", ingest_hash=ingest_hash)
                    
                except Exception as e:
                    print(f"[ERROR] Pipeline failed for PMID {pmid}: {e}")
                    import traceback
                    traceback.print_exc()
                    update_curated_status(processing_id, pmid, list_path, "error", ingest_hash=ingest_hash)
                    error_count += 1

                if processed_count % 10 == 0:
                    print(f"\n{'='*80}")
                    print(f"PROGRESS: {processed_count} processed, {error_count} errors")
                    print(f"{'='*80}\n")

    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Manual stop requested.")

    except Exception as e:
        print(f"\n[FATAL ERROR] {e}")
        import traceback
        traceback.print_exc()

    finally:
        print(f"\n\n{'='*80}")
        print("PIPELINE COMPLETE")
        print(f"{'='*80}")
        print(f"Total processed: {processed_count}")
        print(f"Total errors: {error_count}")
        print(f"Output directory: {curation_dir}")
        print(f"Curated list path: {list_path}")
        print(f"{'='*80}\n")
