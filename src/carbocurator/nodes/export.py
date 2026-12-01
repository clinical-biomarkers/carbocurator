"""N08 — exporter: appends the article to the batch JSONL files."""

from typing import Any, Dict, List, Optional
from pathlib import Path
import json


from carbocurator.state import AgentState
from carbocurator.roles import ROLE_LIST
from carbocurator.console import _print_msg
from carbocurator.config import curation_dir


# Articles per exported batch file.
BATCH_SIZE = 500


# N08 — Exporter
def node_n08_exporter(state: AgentState) -> AgentState:
    """
    Export curation results to JSONL files with batching (BATCH_SIZE curations per file).
    Files are organized in batches: *_batch_001.jsonl, *_batch_002.jsonl, etc.
    """
    _print_msg("INFO", "Running N08: Exporting Curations")

    # Determine batch number by inspecting existing files
    batch_files = sorted(curation_dir.glob("curations_batch_*.jsonl"))
    if batch_files:
        last_batch_file = batch_files[-1]
        try:
            current_batch = int(last_batch_file.stem.split("_")[-1])
        except ValueError:
            current_batch = 1
    else:
        current_batch = 1

    def _count_lines(path: Path) -> int:
        if not path.exists():
            return 0
        with open(path, "r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    curation_batch_path = curation_dir / f"curations_batch_{current_batch:03d}.jsonl"
    articles_in_batch = _count_lines(curation_batch_path)

    if articles_in_batch >= BATCH_SIZE:
        current_batch += 1
        curation_batch_path = curation_dir / f"curations_batch_{current_batch:03d}.jsonl"
        articles_in_batch = 0
    
    runlog_batch_path = curation_dir / f"runlog_batch_{current_batch:03d}.jsonl"
    violations_batch_path = curation_dir / f"violations_batch_{current_batch:03d}.jsonl"
    errors_batch_path = curation_dir / f"errors_batch_{current_batch:03d}.jsonl"
    reasonings_batch_path = curation_dir / f"reasonings_batch_{current_batch:03d}.jsonl"
    tool_calls_batch_path = curation_dir / f"tool_calls_batch_{current_batch:03d}.jsonl"
    metadata_batch_path = curation_dir / f"metadata_batch_{current_batch:03d}.jsonl"
    
    # Extract data from state
    doc = state.get("doc", {})
    ids = state.get("ids", {})
    screening = state.get("screening", {})
    flags = state.get("flags", {})
    entities = state.get("candidates", {}).get("entities", [])
    cleaned_relations = state.get("cleaned", {}).get("relations", [])
    corpus_indexed = state.get("corpus_indexed", {})
    violations = state.get("violations", [])

    # Reconstruct evidence sentence text from the relation's locators (was previously done in N07).
    _locator_by_index: Dict[int, Dict[str, Any]] = {}
    for _k, _entry in corpus_indexed.items():
        _gi = _entry.get("global_index")
        if isinstance(_gi, int):
            _locator_by_index[_gi] = _entry

    def _evidence_sentences_for(rel_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for loc in rel_obj.get("evidence_locators", []) or []:
            entry = None
            lk = loc.get("locator_key")
            if lk and lk in corpus_indexed:
                entry = corpus_indexed[lk]
            else:
                gi = loc.get("global_index", loc.get("sentence_index"))
                if isinstance(gi, int):
                    entry = _locator_by_index.get(gi)
            if entry:
                out.append({
                    "sentence": entry.get("sentence"),
                    "section": entry.get("section"),
                    "sentence_index": loc.get("sentence_index", entry.get("global_index")),
                })
        return out
    provenance = state.get("provenance", {}) or {}
    state_messages = state.get("messages", []) or []
    state_reasonings = state.get("reasonings", []) or []
    llm_logs = state.get("llm_logs", []) or []

    batch_article_index = articles_in_batch

    entity_lookup: Dict[str, Dict[str, Any]] = {}
    for ent in entities:
        surface = (ent.get("glycan_structure_term") or "").strip().lower()
        if surface and surface not in entity_lookup:
            entity_lookup[surface] = ent

    def _export_entity_metadata(rel_obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        candidate_meta = rel_obj.get("glycan_entity_metadata") or {}
        if candidate_meta:
            return {
                "glycan_structure_term": candidate_meta.get("glycan_structure_term"),
                "non_structural_descriptor": candidate_meta.get("non_structural_descriptor"),
                "alignment": candidate_meta.get("alignment"),
                "aglycon": candidate_meta.get("aglycon"),
            }

        for candidate in [rel_obj.get("glycan_name"), rel_obj.get("glycan_mapped_name")]:
            key = (candidate or "").strip().lower()
            if key and key in entity_lookup:
                ent = entity_lookup[key]
                return {
                    "glycan_structure_term": ent.get("glycan_structure_term"),
                    "non_structural_descriptor": ent.get("non_structural_descriptor"),
                    "alignment": ent.get("alignment"),
                    "aglycon": ent.get("aglycon"),
                }
        return None
    
    # Build comprehensive curation record
    curation_record = {
        "pid": ids.get("processing_id"),
        "pmid": ids.get("pmid"),
        "pmcid": ids.get("pmcid"),
        "title": doc.get("title"),
        ###"abstract": doc.get("abstract"),
        "screening": {
            "decision": screening.get("decision"),
            "reason": screening.get("reason"),
            "study_type": screening.get("study_type"),
            "confidence": screening.get("confidence")
        },
        "flags": flags,
        "provenance": {
            "ingest_hash": provenance.get("ingest_hash"),
            "article_index": provenance.get("article_index"),
            "batch_number": current_batch,
            "batch_offset": batch_article_index,
        },
        "entities": [
            {
                "glycan_structure_term": e.get("glycan_structure_term"),
                "non_structural_descriptor": e.get("non_structural_descriptor"),
                "alignment": e.get("alignment"),
                "aglycon": e.get("aglycon"),
                "chemical_structure": e.get("chemical_structure"),
                "evidence_sentence": e.get("evidence_sentence")
            }
            for e in entities
        ],
        "relations": []
    }
    
    # Add relations with full evidence sentences and role-specific annotations
    for rel in cleaned_relations:
        evidence_sentences = _evidence_sentences_for(rel)
        glycan_entity_metadata = _export_entity_metadata(rel)

        relation_record = {
            "glycan_name": rel.get("glycan_name"),
            "glycan_mapped_name": rel.get("glycan_mapped_name"),
            "glycan_id": rel.get("glycan_id"),
            "glycan_entity_metadata": glycan_entity_metadata,
            "disease_name": rel.get("disease_name"),
            "disease_mapped_name": rel.get("disease_mapped_name"),
            "disease_id": rel.get("disease_id"),
            "specimen": rel.get("specimen"),
            "sample_preparation": rel.get("sample_preparation"),
            "species_name": rel.get("species_name"),
            "species_mapped_name": rel.get("species_mapped_name"),
            "species_id": rel.get("species_id"),
            "protein_name": rel.get("protein_name"),
            "protein_mapped_name": rel.get("protein_mapped_name"),
            "protein_id": rel.get("protein_id"),
            # UniProt for a single-gene product, GO for a multi-chain complex — without this the
            # accession type is ambiguous downstream.
            "protein_ontology": rel.get("protein_ontology"),
            "biomarker_role": rel.get("biomarker_role", []),
            "role_annotations": rel.get("role_annotations", {}),
            "is_multicomponent": bool(rel.get("is_multicomponent")),
            "direction": rel.get("direction"),
            "metrics": rel.get("metrics", []),
            "measurement_method": rel.get("measurement_method", []),
            "evidence_sentences": evidence_sentences,
        }

        # Include normalization info if present
        if rel.get("glycan_normalized"):
            relation_record["glycan_normalized"] = rel.get("glycan_normalized")
            relation_record["normalization_note"] = rel.get("normalization_note")

        curation_record["relations"].append(relation_record)
    
    # Build runlog record
    runlog_record = {
        "processing_id": ids.get("processing_id"),
        "pmid": ids.get("pmid"),
        "pmcid": ids.get("pmcid"),
        "screening_decision": screening.get("decision"),
        "study_type": screening.get("study_type"),
        "text_mode": flags.get("text_mode", "abstract"),
        "counts": {
            "entities": len(entities),
            "relations_extracted": len(state.get("candidates", {}).get("relations", [])),
            "relations_mapped": len(state.get("mapped", {}).get("relations", [])),
            "relations_validated": len(state.get("validated", {}).get("relations", [])),
            "relations_final": len(cleaned_relations),
            "violations": len(violations)
        },
        # Panels that lost every component but one: the surviving row still claims panel
        # membership, so a rising count here means the validator is judging components
        # against a whole-panel standard again.
        "single_survivor_panel": bool(
            len(cleaned_relations) == 1 and cleaned_relations[0].get("is_multicomponent")
        ),
        "role_distribution": {
            role: sum(1 for rel in cleaned_relations if role in (rel.get("biomarker_role") or []))
            for role in ROLE_LIST
        },
        # Which ontology lookup tier answered each resolve, per entity type
        "ontology_match_types": state.get("ontology_match_stats", {}) or {},
        "provenance": {
            "ingest_hash": provenance.get("ingest_hash"),
            "article_index": provenance.get("article_index"),
            "batch_number": current_batch,
            "batch_offset": batch_article_index,
        },
    }
    
    # Write curation record
    with open(curation_batch_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(curation_record, ensure_ascii=False) + "\n")
    
    # Write runlog record
    with open(runlog_batch_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(runlog_record, ensure_ascii=False) + "\n")
    
    # Write violations if any
    if violations:
        violation_record = {
            "pmid": ids.get("pmid"),
            "violations": violations
        }
        with open(violations_batch_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(violation_record, ensure_ascii=False) + "\n")

    def _serialize_message(msg: Any) -> Dict[str, Any]:
        try:
            role = getattr(msg, "type", getattr(msg, "role", msg.__class__.__name__))
        except Exception:
            role = msg.__class__.__name__
        
        content = None
        try:
            content = getattr(msg, "content", None)
        except Exception:
            content = None
            
        # Fallback to str if not directly accessible
        if content is None:
            try:
                content = str(msg)
            except Exception:
                content = "[unserializable message]"
        return {"role": role, "content": content}

    # Write state messages (errors) to errors batch file
    if state_messages:
        errors_record = {
            "processing_id": ids.get("processing_id"),
            "pmid": ids.get("pmid"),
            "error_messages": [_serialize_message(m) for m in state_messages][1:], # drop the leading system message, keep all real errors
        }
        with open(errors_batch_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(errors_record, ensure_ascii=False) + "\n")

    # Write reasonings to reasonings batch file
    if state_reasonings:
        reasonings_record = {
            "processing_id": ids.get("processing_id"),
            "pmid": ids.get("pmid"),
            "reasonings": [_serialize_message(m) for m in state_reasonings],
        }
        with open(reasonings_batch_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(reasonings_record, ensure_ascii=False) + "\n")

    # Write tool calls to tool_calls batch file
    if llm_logs:
        tool_calls_record = {
            "processing_id": ids.get("processing_id"),
            "pmid": ids.get("pmid"),
            "tool_calls": [
                {
                    "node": log.get("node"),
                    "tool_calls": log.get("tool_calls"),
                }
                for log in llm_logs
                if log.get("tool_calls") is not None and log.get("tool_calls") != [] # little sloppy here
            ],
        }
        if tool_calls_record["tool_calls"]:
            with open(tool_calls_batch_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(tool_calls_record, ensure_ascii=False) + "\n")

    # Write metadata to metadata batch file
    if llm_logs:
        metadata_record = {
            "processing_id": ids.get("processing_id"),
            "pmid": ids.get("pmid"),
            "metadata": [
                {
                    "node": log.get("node"),
                    "metadata": log.get("metadata"),
                }
                for log in llm_logs
                if log.get("metadata") is not None
            ],
        }
        if metadata_record["metadata"]:
            with open(metadata_batch_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(metadata_record, ensure_ascii=False) + "\n")
    
    articles_in_batch += 1
    _print_msg("INFO", f"[N08] Exported to batch {current_batch:03d} (article {articles_in_batch}/{BATCH_SIZE})")
    
    return {
        "outputs": {
            "curation_batch_path": str(curation_batch_path),
            "runlog_batch_path": str(runlog_batch_path),
            "violations_batch_path": str(violations_batch_path),
            "errors_batch_path": str(errors_batch_path),
            "reasonings_batch_path": str(reasonings_batch_path),
            "tool_calls_batch_path": str(tool_calls_batch_path),
            "metadata_batch_path": str(metadata_batch_path),
            "batch_number": current_batch,
            "articles_in_batch": articles_in_batch,
            "batch_article_index": batch_article_index,
        }
    }
