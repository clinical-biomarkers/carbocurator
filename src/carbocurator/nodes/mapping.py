"""N05 — ontology mapping: deterministic exact/alias lookups + one bounded adjudication call."""

from typing import Any, Dict, List, Optional, Tuple
import json

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage

from carbocurator.state import AgentState
from carbocurator.prompts import ONTOLOGY_ADJUDICATE_SYS_PROMPT
from carbocurator import ontology as onto
from carbocurator.console import _print_msg
from carbocurator.nodes._call import invoke_and_parse
from carbocurator.models import adjudicator_model


def _tally_match_type(entity_type: str, res: Dict[str, Any], stats: Dict[str, Dict[str, int]]) -> None:
    """Record which lookup tier answered one resolve, keyed by entity type.

    Matched results carry an explicit match_type (alias/exact/api); unmatched ones
    only carry a status, so "candidates" is recorded as semantic and everything
    else as none. Makes the exact-match hit rate readable straight off the runlog.
    """
    if not isinstance(res, dict):
        return
    tier = res.get("match_type")
    if not tier:
        tier = "semantic" if res.get("status") == "candidates" else "none"
    bucket = stats.setdefault(entity_type, {})
    bucket[tier] = bucket.get(tier, 0) + 1


# N05 — Ontology Mapper (deterministic; no LLM tool-calling loop)
#
# Exact/alias lookups are accepted directly. Semantic-only candidates from all relations are
# collected into ONE bounded adjudication call, so the model never issues its own tool calls
# (the failure mode of the previous version). No fuzzy matching; a match is never forced.
def node_n05_mapper(state: AgentState) -> AgentState:
    _print_msg("INFO", "Running N05: Ontology Mapping (deterministic)")

    cands = (state.get("candidates", {}) or {}).get("relations", []) or []
    if not cands:
        return {"mapped": {"relations": []}}

    new_messages: List[BaseMessage] = []
    new_reasonings: List[BaseMessage] = []
    llm_logs: List[Dict[str, Any]] = []

    # ---- 1) Resolve every entity deterministically; queue semantic-only hits for adjudication.
    adjudicate_queries: List[Dict[str, Any]] = []
    query_registry: Dict[Tuple[str, str], int] = {}

    def _register(entity_type: str, res: Dict[str, Any]) -> int:
        key = (entity_type, res.get("query") or "")
        if key in query_registry:
            return query_registry[key]
        qid = len(adjudicate_queries)
        adjudicate_queries.append({
            "id": qid, "type": entity_type,
            "query": res.get("query"), "candidates": res.get("candidates", [])[:onto.SEMANTIC_TOP_K],
        })
        query_registry[key] = qid
        return qid

    per_rel: List[Dict[str, Any]] = []
    match_stats: Dict[str, Dict[str, int]] = {}
    for r in cands:
        species_res = onto.resolve_species(r.get("species"))  # defaults to human when unnamed
        rr = {
            "glycan": onto.resolve_glycan(r.get("glycan")),
            "disease": onto.resolve_disease(r.get("disease")),
            "specimen": onto.resolve_specimen(r.get("specimen")),
            "species": species_res,
            "protein": onto.resolve_protein(r.get("protein_name"), species_res.get("mapped_name")),
        }
        for etype, res in rr.items():
            _tally_match_type(etype, res, match_stats)
        for etype in ("glycan", "disease", "specimen", "protein"):
            if rr[etype].get("status") == "candidates":
                rr[etype]["_adj_id"] = _register(etype, rr[etype])
        per_rel.append(rr)

    # ---- 2) Single bounded adjudication call for all semantic candidates.
    decisions: Dict[int, Optional[str]] = {}
    if adjudicate_queries:
        resp, m, r2, adj_json, log = invoke_and_parse(
            SystemMessage(content=ONTOLOGY_ADJUDICATE_SYS_PROMPT),
            HumanMessage(content=json.dumps({"queries": adjudicate_queries}, ensure_ascii=False)),
            adjudicator_model, node_id="n05_adjudicate",
        )
        new_messages += m; new_reasonings += r2; llm_logs.append(log)
        if isinstance(adj_json, dict):
            for d in adj_json.get("decisions", []) or []:
                try:
                    decisions[int(d.get("id"))] = d.get("accepted_entry")
                except (TypeError, ValueError):
                    continue

    # ---- 3) Build mapped relations.
    def _finalize(res: Dict[str, Any], parse_kind: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        st = res.get("status")
        if st == "matched":
            return res.get("mapped_name"), res.get("mapped_id"), res.get("ontology")
        if st == "candidates":
            acc = decisions.get(res.get("_adj_id"))
            if acc:
                parsed = onto.parse_accepted_entry(parse_kind, acc)
                return parsed.get("mapped_name"), parsed.get("mapped_id"), parsed.get("ontology")
        return None, None, None

    mapped: List[Dict[str, Any]] = []
    for r, rr in zip(cands, per_rel):
        g_name, g_id, g_onto = _finalize(rr["glycan"], "glycan")
        d_name, d_id, d_onto = _finalize(rr["disease"], "disease")
        sp_name, sp_id, sp_onto = _finalize(rr["specimen"], "specimen")
        pr_name, pr_id, pr_onto = _finalize(rr["protein"], "protein")
        species_res = rr["species"]

        mapped.append({
            "glycan_name": onto.normalize_glycan_term(r.get("glycan")),
            "glycan_mapped_name": g_name,
            "glycan_id": g_id,
            "disease_name": r.get("disease"),
            "disease_mapped_name": d_name,
            "disease_id": d_id,
            "specimen": {
                "original": r.get("specimen"),
                "annotation": r.get("specimen_annotation"),
                "mapped_name": sp_name,
                "mapped_id": sp_id,
                "category": rr["specimen"].get("category"),
                "ontology": sp_onto,
                # "extracted" = the model put it in the relation; "evidence_backfill" = recovered
                # deterministically from the relation's own evidence sentences.
                "source": r.get("specimen_source") or ("extracted" if r.get("specimen") else None),
            },
            "sample_preparation": r.get("sample_preparation"),
            "species_name": species_res.get("query"),
            "species_mapped_name": species_res.get("mapped_name"),
            "species_id": species_res.get("mapped_id"),
            "protein_name": rr["protein"].get("query"),
            "protein_mapped_name": pr_name,
            "protein_id": pr_id,
            "protein_ontology": pr_onto,
            "biomarker_role": r.get("biomarker_role", []),
            "role_annotations": r.get("role_annotations", {}),
            "is_multicomponent": bool(r.get("is_multicomponent")),
            "direction": r.get("change") or r.get("direction"),
            "evidence_locators": r.get("evidence_locators", []),
            "metrics": r.get("metrics", []),
            "measurement_method": r.get("measurement_method", []),
            "notes": None,
        })

    node_output: Dict[str, Any] = {"mapped": {"relations": mapped}}
    if new_messages: node_output["messages"] = new_messages
    if new_reasonings: node_output["reasonings"] = new_reasonings
    if llm_logs: node_output["llm_logs"] = llm_logs
    if match_stats: node_output["ontology_match_stats"] = match_stats
    return node_output
