"""N04 / N04a — role-driven relation extraction: role-ID -> per-role describe -> per-role structure."""

from typing import Any, Dict, List, Optional, Tuple
import json
import re

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage

from carbocurator.state import AgentState
from carbocurator.prompts import ROLE_ID_SYS_PROMPT, build_describe_prompt, build_structure_prompt
from carbocurator.roles import canonical_role
from carbocurator.schemas import build_structure_schema, build_role_id_schema
from carbocurator import ontology as onto
from carbocurator.console import _print_msg
from carbocurator.nodes._call import invoke_and_parse
from carbocurator.text.normalize import normalize_lookup_key
from carbocurator.text.corpus import build_index_lookup, index_corpus, assemble_summarized_fulltext_for_ner
from carbocurator.models import re_model


# N04 — Relation Extraction (role-driven; shared by full-text and abstract paths)
#
# Three steps, each a SIMPLE single-purpose call (the operating constraint of gpt-oss:20b):
#   (1) role-ID   — which of the 7 BEST roles the article supports + the glycans for each
#   (2) describe  — per present role, a role-specific guided-question prose description
#   (3) structure — per present role, grammar-constrained JSON with that role's schema
# The extraction path (prompt + output schema) therefore changes with the inferred role.

def _assemble_re_text(title, corpus_indexed, section_titles, summarized_sections, entities, char_cap):
    """Build the sentence-tagged article text plus the <ENTITIES> block."""
    text = assemble_summarized_fulltext_for_ner(title, corpus_indexed, section_titles, summarized_sections)
    entity_list_str = json.dumps([
        {
            "glycan_structure_term": e.get("glycan_structure_term"),
            "alignment": e.get("alignment"),
            "aglycon": e.get("aglycon"),
            "chemical_structure": e.get("chemical_structure"),
        }
        for e in entities
    ], indent=2)
    text += f"\n\n<ENTITIES>\n{entity_list_str}\n</ENTITIES>\n"
    return text[:char_cap]


# Free-text/pass-through fields the folded relation may carry when the host does not. The host
# always wins a conflict; this only fills blanks, so folding can never overwrite an extraction.
_ABSORB_FILL_IF_BLANK = (
    "sample_preparation", "specimen_annotation", "protein_name", "species",
)
_ABSORB_UNION_LISTS = ("measurement_method", "metrics")


def _absorb(base: Dict[str, Any], rel: Dict[str, Any]) -> None:
    """Fold `rel` into `base`: union roles, role annotations, evidence and list fields."""
    for role in rel.get("biomarker_role", []):
        if role not in base.setdefault("biomarker_role", []):
            base["biomarker_role"].append(role)
    base.setdefault("role_annotations", {}).update(rel.get("role_annotations", {}) or {})
    base["is_multicomponent"] = bool(base.get("is_multicomponent")) or bool(rel.get("is_multicomponent"))
    idxs = list(base.get("evidence_sentence_indexes", []) or [])
    for i in rel.get("evidence_sentence_indexes", []) or []:
        if i not in idxs:
            idxs.append(i)
    base["evidence_sentence_indexes"] = idxs
    for key in _ABSORB_FILL_IF_BLANK:
        if not base.get(key) and rel.get(key):
            base[key] = rel[key]
    for key in _ABSORB_UNION_LISTS:
        merged_list = list(base.get(key) or [])
        for item in rel.get(key) or []:
            if item not in merged_list:
                merged_list.append(item)
        if merged_list:
            base[key] = merged_list


def _merge_role_relations(relations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge relations that share glycan+disease+direction across role passes, so a glycan that
    plays several roles becomes one relation with a role list and role-keyed annotations.

    Two passes. The first keys on the specimen too, because the same glycan measured in serum and
    in tissue are genuinely different biomarker claims. The second folds any specimen-LESS relation
    into a specimen-bearing sibling with the same glycan+disease+direction: a null specimen states
    nothing, so keeping it as a separate row would emit a duplicate claim stripped of the very
    annotation (specimen with id) the curation is after.
    """
    merged: Dict[Tuple, Dict[str, Any]] = {}
    for rel in relations:
        key = (
            str(rel.get("glycan", "")).strip().lower(),
            str(rel.get("disease", "")).strip().lower(),
            str(rel.get("change", "")).strip().lower(),
            str(rel.get("specimen") or "").strip().lower(),
        )
        if key not in merged:
            merged[key] = rel
            continue
        _absorb(merged[key], rel)

    out: List[Dict[str, Any]] = []
    with_specimen: Dict[Tuple, Dict[str, Any]] = {}
    for rel in merged.values():
        core = (
            str(rel.get("glycan", "")).strip().lower(),
            str(rel.get("disease", "")).strip().lower(),
            str(rel.get("change", "")).strip().lower(),
        )
        if str(rel.get("specimen") or "").strip():
            with_specimen.setdefault(core, rel)
            out.append(rel)
    for rel in merged.values():
        if str(rel.get("specimen") or "").strip():
            continue
        core = (
            str(rel.get("glycan", "")).strip().lower(),
            str(rel.get("disease", "")).strip().lower(),
            str(rel.get("change", "")).strip().lower(),
        )
        host = with_specimen.get(core)
        if host is not None:
            _absorb(host, rel)
        else:
            out.append(rel)
    return out


# Deterministic specimen backfill.
#
# The structure step leaves `specimen` null on most relations even when the supporting sentence
# names the sample outright, and an unmapped specimen is the single biggest hole in the curation
# (specimen-with-id is a priority annotation). This recovers the unambiguous cases WITHOUT
# touching the prompts.
#
# Only BODY FLUIDS are recovered. Organ names are deliberately excluded: "liver", "colon",
# "breast" and friends appear inside disease names ("liver cirrhosis", "breast cancer") far more
# often than as the sample, so recovering them would invent specimens. Fluids never occur inside
# a disease name. Every surface form below is already a SPECIMEN_ALIASES key, so a backfilled
# specimen is guaranteed to resolve to a UBERON id through the normal N05 path — no new
# vocabulary, no fuzzy matching, and the relation still goes through ontology resolution.
_FLUID_SPECIMEN_SURFACES = [
    "cerebrospinal fluid", "synovial fluid", "peripheral blood", "whole blood",
    "blood serum", "blood plasma", "serum", "sera", "plasma", "blood",
    "urine", "saliva", "csf",
]
# longest first so "blood serum" wins over "serum"/"blood"
_RE_FLUID = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in sorted(_FLUID_SPECIMEN_SURFACES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def _backfill_specimen_from_evidence(evidence_texts: List[str]) -> Optional[str]:
    """The one body fluid named in this relation's own evidence, or None.

    Abstains when the evidence names two different fluids (serum AND cerebrospinal fluid), since
    there is then no way to tell which one the measurement was made in.
    """
    text = " ".join(t for t in evidence_texts if t)
    if not text:
        return None
    found: List[str] = []
    concepts = set()
    for m in _RE_FLUID.finditer(text):
        surface = m.group(1).lower()
        entry = onto.SPECIMEN_ALIASES.get(surface)
        if entry is None:
            continue
        if entry not in concepts:
            concepts.add(entry)
            found.append(surface)
    if len(concepts) != 1:
        return None
    return found[0]


def _postprocess_relations(extracted: List[Dict[str, Any]], corpus_indexed: Dict[str, Any]) -> None:
    """In place: resolve evidence locators, normalize methods/metrics, detect negation, and
    backfill an unambiguous body-fluid specimen when the extractor left one out."""
    index_lookup = build_index_lookup(corpus_indexed)
    for rel in extracted:
        sentence_indexes = rel.get("evidence_sentence_indexes", []) or []
        evidence_locators: List[Dict[str, Any]] = []
        evidence_texts: List[str] = []
        normalized_indexes: List[int] = []
        for s_idx in sentence_indexes:
            try:
                s_idx_int = int(s_idx)
            except (TypeError, ValueError):
                continue
            lookup = index_lookup.get(s_idx_int)
            if not lookup:
                continue
            locator_key, loc = lookup
            evidence_locators.append({
                "section_id": loc.get("section", ""),
                "sentence_index": s_idx_int,
                "global_index": s_idx_int,
                "char_start": loc.get("char_start", 0),
                "char_end": loc.get("char_end", 0),
                "locator_key": locator_key,
            })
            evidence_texts.append(loc.get("sentence", ""))
            normalized_indexes.append(s_idx_int)
        rel["evidence_locators"] = evidence_locators
        if normalized_indexes:
            rel["evidence_sentence_indexes"] = normalized_indexes
        rel["measurement_method"] = list(rel.get("measurement_method") or [])
        rel["metrics"] = [
            {"name": m.get("name", ""), "value": m.get("value"), "raw": m.get("raw")}
            for m in (rel.get("metrics", []) or [])
        ]
        if not str(rel.get("specimen") or "").strip():
            recovered = _backfill_specimen_from_evidence(evidence_texts)
            if recovered:
                rel["specimen"] = recovered
                rel["specimen_source"] = "evidence_backfill"


def run_role_driven_re(state, re_text, corpus_indexed, entities, node_prefix):
    """Role-ID -> per-role describe -> per-role structure -> merge. Returns a node output dict."""
    messages: List[BaseMessage] = []
    reasonings: List[BaseMessage] = []
    llm_logs: List[Dict[str, Any]] = []

    entity_terms = [e.get("glycan_structure_term") for e in entities if e.get("glycan_structure_term")]
    cands = state.get("candidates", {}) or {}
    if not entity_terms:
        cands["relations"] = []
        return {"candidates": cands}

    # Step 1 — role identification (grammar-constrained)
    rid_model = re_model.bind(format=build_role_id_schema())
    rid_resp, m, r, rid_json, log = invoke_and_parse(
        SystemMessage(content=ROLE_ID_SYS_PROMPT), HumanMessage(content=re_text),
        rid_model, node_id=f"{node_prefix}_roleid",
    )
    messages += m; reasonings += r; llm_logs.append(log)

    # Normalized lookup so minor reformatting (case/whitespace) by the role-ID or structure model
    # does not drop a glycan that the NER step did extract; canonicalize back to the NER surface.
    def _ekey(s: Optional[str]) -> str:
        # Same canonicalisation the ontology dictionaries use, so an invisible soft hyphen or a
        # typographic dash in the structure model's output cannot orphan a glycan from its own
        # NER surface form.
        return normalize_lookup_key(s)
    entity_norm = {_ekey(t): t for t in entity_terms}

    def _bgsl_key(term: Optional[str]) -> Optional[str]:
        """The bGSL id a glycan term resolves to by EXACT term/synonym lookup, else None."""
        if not term:
            return None
        res = onto.resolve_glycan(term)
        return res.get("mapped_id") if res.get("match_type") in ("exact", "alias") else None

    entity_by_bgsl = {}
    for t in entity_terms:
        key = _bgsl_key(t)
        if key:
            entity_by_bgsl.setdefault(key, t)

    roles_present: List[Tuple[str, List[str]]] = []
    for item in (rid_json.get("roles", []) if isinstance(rid_json, dict) else []):
        role = canonical_role(item.get("role"))
        glys = [entity_norm[_ekey(g)] for g in (item.get("glycans") or []) if _ekey(g) in entity_norm]
        if role and glys:
            roles_present.append((role, glys))
    multicomponent = bool(rid_json.get("multicomponent")) if isinstance(rid_json, dict) else False

    # Safe default: if triage found no role, treat entities as current-state (diagnostic) candidates.
    if not roles_present:
        roles_present = [("diagnostic", entity_terms)]
        messages.append(AIMessage(content=f"Node_{node_prefix}. NOTE: role-ID empty; defaulted to diagnostic."))

    all_relations: List[Dict[str, Any]] = []
    for role, glys in roles_present:
        # Step 2 — describe (free-text prose grounded in the article text; not JSON)
        d_resp, dm, dr, _dj, dlog = invoke_and_parse(
            SystemMessage(content=build_describe_prompt(role, glys)), HumanMessage(content=re_text),
            re_model, node_id=f"{node_prefix}_{role}_describe", expect_json=False,
        )
        messages += dm; reasonings += dr; llm_logs.append(dlog)
        # gpt-oss sometimes emits the whole description into the reasoning (analysis) channel and
        # leaves the final channel empty; the reasoning IS the verbal description, so fall back to it.
        describe_text = (d_resp.get("output") or "").strip() or (d_resp.get("reasoning") or "").strip()
        if not describe_text:
            continue

        # Step 3 — structure (grammar-constrained to this role's schema; description-only input).
        #
        # Asked for N glycans at once, the model sometimes emits fewer than it was given: with
        # repeat_penalty applied over the whole generation, writing several near-identical JSON
        # objects pushes the later ones off-distribution. Measured on a 4-component panel over 3
        # repeats: the batched call returned 1, 4, 4 of 4, and the losses were tail-biased
        # (position 1 never lost; positions 2-4 lost together).
        #
        # The fix is adaptive rather than unconditional. Always splitting into one call per glycan
        # recovered 4/4 every time BUT filled noticeably fewer context fields (61% vs 73%) and
        # invented variant spellings ("trigallactosylated"), because a single-glycan call has less
        # to anchor on. So: batch first, then re-ask ONLY for components the batch dropped that
        # the description demonstrably describes. Costs nothing when the batch succeeds.
        s_model = re_model.bind(format=build_structure_schema(role))

        def _structure_call(ask: List[str], node: str) -> List[Dict[str, Any]]:
            struct_input = (
                f"<ENTITIES>\n{json.dumps(ask)}\n</ENTITIES>\n\n"
                f"<DESCRIPTION>\n{describe_text}\n</DESCRIPTION>"
            )
            _resp, _m, _r, sj, _log = invoke_and_parse(
                SystemMessage(content=build_structure_prompt(role)),
                HumanMessage(content=struct_input), s_model, node_id=node,
            )
            messages.extend(_m); reasonings.extend(_r); llm_logs.append(_log)
            return (sj.get("relations", []) if isinstance(sj, dict) else []) or []

        raw_rels = _structure_call(glys, f"{node_prefix}_{role}_structure")

        if len(glys) > 1:
            returned = {_ekey(r.get("glycan")) for r in raw_rels}
            described = _ekey(describe_text)
            for gly in glys:
                if _ekey(gly) in returned or _ekey(gly) not in described:
                    continue  # already structured, or the description never covered it
                messages.append(AIMessage(content=(
                    f"Node_{node_prefix}_{role}_structure. NOTE: {gly!r} was described but missing "
                    f"from the batched output; re-asking for it alone."
                )))
                raw_rels += _structure_call([gly], f"{node_prefix}_{role}_structure_retry")

        for rel in raw_rels:
            canon = entity_norm.get(_ekey(rel.get("glycan")))
            if canon is None:
                # Before dropping it: the structure model sometimes writes a bGSL EXACT SYNONYM of
                # the entity instead of the entity's own surface ("bisecting N-acetylglucosamine"
                # for "bisecting GlcNAc"). That is the same glycan, so resolve both through bGSL
                # and accept when they land on the same term — still an exact-match test, no
                # fuzziness, and it recovers a real relation the filter used to discard.
                canon = entity_by_bgsl.get(_bgsl_key(rel.get("glycan")))
            if canon is None:
                # Do not admit glycans outside the NER entity list — but say so. This used to be
                # a bare `continue`, which made a whole class of loss invisible: the structure
                # model occasionally retypes a glycan (an invisible character, a variant
                # spelling) and the relation vanished with no violation, message or counter.
                messages.append(AIMessage(content=(
                    f"Node_{node_prefix}_{role}_structure. WARN: dropped relation for glycan "
                    f"{rel.get('glycan')!r} — not in the NER entity list."
                )))
                continue
            rel["glycan"] = canon  # canonicalize to the NER surface form
            rel["biomarker_role"] = [role]
            rel["role_annotations"] = {role: rel.get("role_annotations", {}) or {}}
            rel["is_multicomponent"] = bool(rel.get("is_multicomponent")) or multicomponent
            all_relations.append(rel)

    merged = _merge_role_relations(all_relations)
    _postprocess_relations(merged, corpus_indexed)

    cands["relations"] = merged
    _print_msg("INFO", f"[{node_prefix}] roles={[r for r,_ in roles_present]} relations={len(merged)}")
    out = {"candidates": cands}
    if messages: out["messages"] = messages
    if reasonings: out["reasonings"] = reasonings
    if llm_logs: out["llm_logs"] = llm_logs
    return out


# N04 — Full Text RE
def node_n04_fulltext_re(state: AgentState) -> AgentState:
    _print_msg("INFO", "Running N04: Relation Extraction (full text, role-driven)")
    corpus_indexed = state.get("corpus_indexed", {})
    section_titles = list(dict.fromkeys(v["section"] for v in corpus_indexed.values()))
    summarized_sections = state.get("summarized_sections", {})
    entities = state.get("candidates", {}).get("entities", [])
    title = state.get("doc", {}).get("title", "")
    re_text = _assemble_re_text(title, corpus_indexed, section_titles, summarized_sections, entities, 150000)
    return run_role_driven_re(state, re_text, corpus_indexed, entities, "n04")


# N04a — Abstract-only RE
def node_n04a_abstract_re(state: AgentState) -> AgentState:
    _print_msg("INFO", "Running N04a: Relation Extraction (abstract, role-driven)")
    doc = state.get("doc", {})
    title = doc.get("title", "")
    abstract = doc.get("abstract", "")
    entities = state.get("candidates", {}).get("entities", [])
    abstract_indexed = state.get("corpus_indexed", {})
    if not abstract_indexed:
        abstract_indexed = index_corpus({"Title": title, "Abstract": abstract})
    section_titles = list(dict.fromkeys(v["section"] for v in abstract_indexed.values()))
    re_text = _assemble_re_text(title, abstract_indexed, section_titles, {}, entities, 12000)
    return run_role_driven_re(state, re_text, abstract_indexed, entities, "n04a")
