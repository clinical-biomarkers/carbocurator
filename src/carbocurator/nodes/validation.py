"""N06 — role-aware validation of each mapped relation, then deduplication."""

from typing import Any, Dict, List, Optional, Tuple
from copy import deepcopy
import json

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage

from carbocurator.state import AgentState
from carbocurator.prompts import VALIDATION_SYS_PROMPT
from carbocurator.roles import canonical_role, ROLE_SPECS
from carbocurator import ontology as onto
from carbocurator.console import _print_msg
from carbocurator.nodes._call import invoke_and_parse
from carbocurator.models import validator_model


def _norm(s: Optional[str]) -> str:
    return (s or "").strip()

def _dedup_relations(relations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deduplicate relations by key fields with evidence merging.

    Dedup key: (glycan_id, disease_id, direction, specimen.mapped_id, specimen.annotation, species_id)
    - Merges evidence_locators, metrics, measurement_method from duplicates
    - Unions biomarker_role and role_annotations: two rows that collapse here may have come from
      different role passes (or from a split), and dropping the loser's roles would silently
      discard the role annotations that the whole per-role extraction exists to produce.
    - Preserves first occurrence of other fields

    Input shape expected similar to RelationCandidate / MappedRelation dicts.
    """
    seen: Dict[Tuple, Dict[str, Any]] = {}
    for r in relations or []:
        specimen_info = r.get("specimen") or {}
        if isinstance(specimen_info, dict):
            specimen_key = _norm(
                str(
                    specimen_info.get("mapped_id")
                    or specimen_info.get("mapped_name")
                    or specimen_info.get("original")
                    or ""
                )
            )
        else:
            specimen_key = _norm(str(specimen_info))

        # The specimen annotation is part of the key: tumour tissue and adjacent normal tissue of
        # the same organ are different biomarker claims, not duplicates.
        specimen_annotation_key = _norm(
            str((specimen_info.get("annotation") if isinstance(specimen_info, dict) else "") or "")
        )
        key = (
            _norm(str(r.get("glycan_id") or r.get("glycan") or "")),
            _norm(str(r.get("disease_id") or r.get("disease") or "")),
            _norm(str(r.get("direction") or "")),
            specimen_key,
            specimen_annotation_key,
            _norm(str(r.get("species_id") or "")),
        )
        if key not in seen:
            seen[key] = deepcopy(r)
            seen[key]["evidence_locators"] = list(r.get("evidence_locators", []))
            seen[key]["metrics"] = list(r.get("metrics", []))
            seen[key]["measurement_method"] = list(r.get("measurement_method", []))
        else:
            # Merge evidence locators
            for loc in r.get("evidence_locators", []):
                if loc not in seen[key]["evidence_locators"]:
                    seen[key]["evidence_locators"].append(loc)

            # Merge metrics (by name to avoid duplicates)
            existing_metric_names = {m.get("name") for m in seen[key].get("metrics", [])}
            for metric in r.get("metrics", []):
                if metric.get("name") not in existing_metric_names:
                    seen[key]["metrics"].append(metric)

            # Merge measurement methods
            for method in r.get("measurement_method", []):
                if method not in seen[key]["measurement_method"]:
                    seen[key]["measurement_method"].append(method)

            # Union roles + role annotations (see docstring)
            roles = seen[key].setdefault("biomarker_role", [])
            for role in r.get("biomarker_role") or []:
                if role not in roles:
                    roles.append(role)
            for role, ann in (r.get("role_annotations") or {}).items():
                seen[key].setdefault("role_annotations", {}).setdefault(role, ann)
            seen[key]["is_multicomponent"] = bool(seen[key].get("is_multicomponent")) or bool(
                r.get("is_multicomponent")
            )

    return list(seen.values())


def _role_required_evidence(roles: List[str]) -> str:
    """Natural language summary of what each assigned role's evidence must prove + its required fields."""
    parts = []
    for role in roles or []:
        spec = ROLE_SPECS.get(canonical_role(role) or "")
        if not spec:
            continue
        req = ", ".join(k for k, _ in spec["required_fields"])
        parts.append(f"{spec['label']}: must prove — {spec['must_prove']} (required: {req})")
    return " | ".join(parts) if parts else "(no role assigned)"


# N06 — Validate & Refine
def _specimen_from_text(text: Optional[str], annotation: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Build the mapped-specimen shape from a validator-supplied specimen string.

    n05 has already run, so there is no adjudicator left to arbitrate semantic
    candidates here; only deterministic (alias/exact) hits are taken and anything
    else is left unmapped for the downstream ontology remap rather than guessed.
    """
    text = (text or "").strip()
    if not text:
        return None
    res = onto.resolve_specimen(text)
    matched = res.get("status") == "matched"
    return {
        "original": text,
        "annotation": annotation,
        "mapped_name": res.get("mapped_name") if matched else None,
        "mapped_id": res.get("mapped_id") if matched else None,
        "category": res.get("category"),
        "ontology": res.get("ontology") if matched else None,
        "source": "validator_fix",
    }


def node_n06_validate_refine(state: AgentState) -> AgentState:
    """
    Validate mapped relations against evidence and refine glycan names.
    
    1. LLM validates evidence alignment
    2. Normalizes glycan names
    3. Splits compound relations into separate biomarkers when appropriate
    4. Deduplicates final relation list
    """
    _print_msg("INFO", "Running N06: Evidence Quality Check And Refinement")
    
    doc = state.get("doc", {})
    corpus_indexed = state.get("corpus_indexed", {})
    mapped = state.get("mapped", {}).get("relations", []) or []

    locator_by_index: Dict[int, Dict[str, Any]] = {}
    for key, entry in corpus_indexed.items():
        global_idx = entry.get("global_index")
        if isinstance(global_idx, int):
            locator_by_index[int(global_idx)] = entry
    
    new_messages: List[BaseMessage] = []
    new_reasonings: List[BaseMessage] = []
    llm_logs: List[Dict[str, Any]] = []

    if not mapped:
        return {
            "validated": {"relations": []},
            "cleaned": {"relations": []},
            "violations": [],
        }
    
    # Process each relation
    refined_relations: List[Dict[str, Any]] = []
    new_violations: List[Dict[str, Any]] = []
    
    for idx, rel in enumerate(mapped):
        # Fetch evidence sentences
        evidence_locators = rel.get("evidence_locators", [])
        evidence_sentences = []
        
        for loc in evidence_locators:
            sentence_text = ""
            locator_key = loc.get("locator_key")

            if locator_key and locator_key in corpus_indexed:
                entry = corpus_indexed[locator_key]
                sentence_text = entry.get("sentence", "")
                loc.setdefault("section_id", entry.get("section", ""))
            else:
                global_idx = loc.get("global_index", loc.get("sentence_index"))
                if isinstance(global_idx, int):
                    entry = locator_by_index.get(int(global_idx))
                    if entry:
                        sentence_text = entry.get("sentence", "")
                        loc.setdefault("section_id", entry.get("section", ""))
                        loc.setdefault("locator_key", entry.get("locator_key"))

            if sentence_text:
                evidence_sentences.append(sentence_text)
        
        # Prepare context for LLM
        specimen_info = rel.get("specimen") or {}
        validation_context = {
            "relation_index": idx,
            "glycan_name": rel.get("glycan_name"),
            "glycan_mapped_name": rel.get("glycan_mapped_name"),
            "glycan_id": rel.get("glycan_id") or "unmapped",
            "disease_name": rel.get("disease_name"),
            "disease_mapped_name": rel.get("disease_mapped_name"),
            "disease_id": rel.get("disease_id") or "unmapped",
            "specimen": specimen_info,
            "species_name": rel.get("species_name"),
            "species_mapped_name": rel.get("species_mapped_name"),
            "species_id": rel.get("species_id"),
            "protein_name": rel.get("protein_name"),
            "protein_mapped_name": rel.get("protein_mapped_name"),
            "protein_id": rel.get("protein_id"),
            "protein_ontology": rel.get("protein_ontology"),
            "biomarker_role": rel.get("biomarker_role", []),
            "role_annotations": rel.get("role_annotations", {}),
            "role_required_evidence": _role_required_evidence(rel.get("biomarker_role", [])),
            # The validator must know it is judging ONE COMPONENT of a panel, not a standalone
            # marker — without this it rejects components for "not distinguishing disease alone".
            "is_multicomponent": bool(rel.get("is_multicomponent")),
            "direction": rel.get("direction"),
            "metrics": rel.get("metrics", []),
            "measurement_method": rel.get("measurement_method", []),
            "evidence_sentences": evidence_sentences,
            "title": doc.get("title", ""),
            "abstract": doc.get("abstract", "")[:4000]  # First 4000 chars for context
        }
        
        sm = SystemMessage(content=VALIDATION_SYS_PROMPT)
        hm = HumanMessage(content=json.dumps({"relations": [validation_context]}, indent=2))
        
        resp, parse_messages, parse_reasonings, validation_json, val_log = invoke_and_parse(sm, hm, validator_model, node_id=f"n06_rel_{idx}")
        llm_logs.append(val_log)
        new_messages.extend(parse_messages)
        new_reasonings.extend(parse_reasonings)

        try:
            validated_rels = validation_json.get("relations", [])
            
            if not validated_rels:
                # Fallback: keep original
                refined_relations.append(rel)
                continue
            
            val_rel = validated_rels[0]  # Should only be one since we sent one
            action = val_rel.get("action", "keep")
            
            if action == "reject":
                # Skip this relation, log as violation
                new_violations.append({
                    "relation_id": idx,
                    "code": "REJECTED_BY_VALIDATOR",
                    "reason": val_rel.get("reason", "Evidence does not support relation"),
                    "details": rel
                })
                continue
            
            elif action == "split":
                # Split into multiple biomarkers
                split_biomarkers = val_rel.get("split_biomarkers", [])
                if split_biomarkers:
                    for split_rel in split_biomarkers:
                        # Preserve original fields, update glycan
                        refined_rel = deepcopy(rel)
                        refined_rel["glycan_name"] = split_rel.get("glycan_name") or rel.get("glycan_name")
                        refined_rel["glycan_mapped_name"] = split_rel.get("glycan_mapped_name") or rel.get("glycan_mapped_name")
                        refined_rel["glycan_id"] = split_rel.get("glycan_id") or rel.get("glycan_id")
                        refined_rel["disease_name"] = split_rel.get("disease_name") or rel.get("disease_name")
                        refined_rel["disease_mapped_name"] = split_rel.get("disease_mapped_name") or rel.get("disease_mapped_name")
                        refined_rel["disease_id"] = split_rel.get("disease_id") or rel.get("disease_id")
                        split_specimen = _specimen_from_text(
                            split_rel.get("specimen"), (rel.get("specimen") or {}).get("annotation")
                        )
                        if split_specimen is not None:
                            refined_rel["specimen"] = split_specimen
                        refined_rel["species_name"] = split_rel.get("species_name") or rel.get("species_name")
                        refined_rel["species_mapped_name"] = split_rel.get("species_mapped_name") or rel.get("species_mapped_name")
                        refined_rel["species_id"] = split_rel.get("species_id") or rel.get("species_id")
                        refined_rel["protein_name"] = split_rel.get("protein_name") or rel.get("protein_name")
                        refined_rel["protein_mapped_name"] = split_rel.get("protein_mapped_name") or rel.get("protein_mapped_name")
                        refined_rel["protein_id"] = split_rel.get("protein_id") or rel.get("protein_id")
                        # Note: If glycan name changed, glycan_id might be null - will need remapping
                        refined_relations.append(refined_rel)
                else:
                    # Fallback: keep original
                    refined_relations.append(rel)
            
            elif action == "fix":
                # Apply fixes (glycan normalization, and a specimen the extractor missed)
                refined_rel = deepcopy(rel)
                fixed_specimen = _specimen_from_text(
                    val_rel.get("specimen_fix"), (rel.get("specimen") or {}).get("annotation")
                )
                if fixed_specimen is not None and not (rel.get("specimen") or {}).get("original"):
                    refined_rel["specimen"] = fixed_specimen
                glycan_normalized = val_rel.get("glycan_normalized")
                if glycan_normalized:
                    # Update glycan name - may need remapping if significantly changed
                    # For now, preserve glycan_id but note that it might need remapping
                    refined_rel["glycan_normalized"] = glycan_normalized
                    refined_rel["normalization_note"] = val_rel.get("reason", "")
                refined_relations.append(refined_rel)
            
            else:  # "keep"
                # Keep as is
                refined_relations.append(rel)
        
        except Exception as e:
            print(f"[N06] Validation error for relation {idx}: {e}")
            new_messages.append(AIMessage(content=f"Node_n06_rel_{idx}. ERROR: {e}"))
            refined_relations.append(rel)
    
    # Deduplicate relations
    deduped = _dedup_relations(refined_relations)
    
    # Final constraint check
    for i, r in enumerate(deduped):
        if not r.get("evidence_locators"):
            new_violations.append({"relation_id": i, "code": "MISSING_EVIDENCE", "details": r})
    
    _print_msg("INFO", f"Validated {len(mapped)} / Refined {len(refined_relations)} / Final {len(deduped)}")
    
    node_output = {
        "validated": {"relations": refined_relations},  # Before dedup, with validation details
        "cleaned": {"relations": deduped},  # After dedup, ready for scoring
        "violations": new_violations,
    }
    if new_messages:
        node_output["messages"] = new_messages
    if new_reasonings:
        node_output["reasonings"] = new_reasonings
    if llm_logs:
        node_output["llm_logs"] = llm_logs
    return node_output
