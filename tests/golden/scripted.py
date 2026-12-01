"""Hand-written replies for the scripted golden run (no GPU, no network).

The replies are schema-valid but invented: they are chosen to drive every branch of the pipeline
(discard paths, full-text and abstract paths, bodyless PMC record, role-ID fallback, batched structure
with a re-ask, glycan synonym canonicalisation, dropped out-of-list glycan, specimen backfill and merge,
semantic adjudication, cell line / UniProt lookups, validator keep/fix/split/reject, invalid JSON,
truncation retry, describe reasoning fallback). They say nothing about model quality.

Each reply is computed from the request alone plus `driver.CURRENT` (the article being processed).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from tests.golden import driver

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden"
WORKSPACE = driver.WORKSPACE


# ---------------------------------------------------------------------- helpers
def _sid(text: str, needle: str) -> Optional[int]:
    """<S:n> index of the first sentence containing `needle`."""
    for m in re.finditer(r"<S:(\d+)>(.*?)</S:\1>", text, flags=re.DOTALL):
        if needle.lower() in m.group(2).lower():
            return int(m.group(1))
    return None


def _llm(content: str, reasoning: str = "", done_reason: str = "stop") -> Dict[str, Any]:
    out_tokens = max(1, len(content) // 4)
    meta = {
        "model": "gpt-oss:20b", "created_at": "2026-01-01T00:00:00.000000Z",
        "done": True, "done_reason": done_reason,
        "total_duration": 2_000_000_000, "load_duration": 100_000_000,
        "prompt_eval_count": 1000, "prompt_eval_duration": 300_000_000,
        "eval_count": out_tokens, "eval_duration": 1_000_000_000,
        "model_name": "gpt-oss:20b", "model_provider": "ollama",
    }
    return {
        "content": content,
        "additional_kwargs": {"reasoning_content": reasoning} if reasoning else {},
        "response_metadata": meta,
        "usage_metadata": {"input_tokens": 1000, "output_tokens": out_tokens, "total_tokens": 1000 + out_tokens},
        "tool_calls": [],
    }


def _j(obj: Any, **kw) -> Dict[str, Any]:
    return _llm(json.dumps(obj, ensure_ascii=False), **kw)


def _rel(glycan, disease, change, specimen, idx, **extra) -> Dict[str, Any]:
    rel = {
        "glycan": glycan, "disease": disease, "change": change, "specimen": specimen,
        "specimen_annotation": None, "sample_preparation": None, "species": None,
        "protein_name": None, "measurement_method": [], "metrics": [],
        "is_multicomponent": False, "evidence_sentence_indexes": [i for i in idx if i is not None],
        "role_annotations": {},
    }
    rel.update(extra)
    return rel


def _call_type(system: str) -> str:
    s = system.strip()
    for prefix, kind in (
        ("You are a biomedical literature screener", "screening"),
        ("You are given a list of section titles", "section_filter"),
        ("You are a scientific article summarization", "summarizer"),
        ("You are part of a glycan biomarker text-mining", "ner"),
        ("You are triaging a glycan biomarker", "role_id"),
        ("You are curating", "describe"),
        ("Convert the verbal", "structure"),
        ("You are an ontology linking adjudicator", "adjudicate"),
        ("You quality-control ONE", "validation"),
    ):
        if s.startswith(prefix):
            return kind
    raise AssertionError(f"unrecognised system prompt: {s[:80]!r}")


# ---------------------------------------------------------------------- per-article scripts
def _screening(pid: str) -> Dict[str, Any]:
    if pid == "PID:0004453":
        return _j({"decision": "IRRELEVANT", "reasoning": "Chicken tissue glycosylation, no human disease.",
                   "study_type": "other", "needs_fulltext": False}, reasoning="Animal study.")
    if pid == "PID:0003552":
        return _j({"decision": "RELEVANT", "reasoning": "msAFP diagnoses HCC with AUC reported.",
                   "study_type": "case-control", "needs_fulltext": False}, reasoning="Clear abstract.")
    return _j({"decision": "RELEVANT", "reasoning": "Glycan biomarker in human disease; details in full text.",
               "study_type": "cohort", "needs_fulltext": True}, reasoning="Needs tables.")


def _ner(pid: str, user: str) -> Dict[str, Any]:
    def ent(term, needle, alignment="whole_structure", aglycon="Asn", desc=None, chem=None):
        return {"glycan_structure_term": term, "non_structural_descriptor": desc, "alignment": alignment,
                "aglycon": aglycon, "chemical_structure": chem,
                "evidence_sentence_index": _sid(user, needle) if needle else None}
    if pid == "PID:0003552":
        return _j({"glycans": [
            ent("monosialylated glycan", "monosialylated AFP (msAFP)"),
            ent("Sialyl Lewis X", None, alignment="substructure", aglycon="R"),
            ent("Monosialylated glycan", "msAFP percentages"),        # duplicate, case-variant
        ]})
    if pid == "PID:0000110":
        return _j({"glycans": [
            ent("A2F bisect N-glycan", "A2F bisect N-glycan in serum increased", chem="GlcNAc2Man3"),
            ent("bisecting GlcNAc", "Bisecting GlcNAc-carrying", alignment="substructure"),
            ent("core fucosylation", "core fucose", alignment="core", desc="neutral"),
        ]})
    if pid == "PID:0000204":
        return _j({"glycans": [ent("branched N-glycan", "number of antennas", alignment="substructure")]})
    if pid == "PID:0001038":
        return _j({"glycans": [ent("A3F", "A3F")]})
    raise AssertionError(pid)


def _role_id(pid: str, user: str) -> Dict[str, Any]:
    driver.CURRENT["_re_text"] = user
    if pid == "PID:0003552":
        return _j({"roles": [
            {"role": "diagnostic", "glycans": ["monosialylated glycan", "sialyl lewis x"], "rationale": "HCC vs LC"},
            {"role": "prognostic", "glycans": ["not an entity"], "rationale": "none"},
        ], "multicomponent": False})
    if pid == "PID:0000110":
        return _j({"roles": [
            {"role": "diagnostic", "glycans": ["A2F bisect N-glycan", "bisecting GlcNAc"], "rationale": "stage"},
            {"role": "monitoring", "glycans": ["A2F bisect N-glycan"], "rationale": "serial"},
        ], "multicomponent": True})
    if pid == "PID:0000204":
        return _j({"roles": [], "multicomponent": False})
    if pid == "PID:0001038":
        return _j({"roles": [{"role": "diagnostic", "glycans": ["A3F"], "rationale": "NASH vs NAFL"}],
                   "multicomponent": False})
    raise AssertionError(pid)


def _describe(pid: str, system: str) -> Dict[str, Any]:
    role = re.search(r"You are curating (\S+) glycan", system).group(1).lower()
    if pid == "PID:0003552":
        return _llm("monosialylated glycan on AFP is higher in HCC than liver cirrhosis in sera (S:6, S:9). "
                    "sialyl lewis x is lower in liver cirrhosis serum.", reasoning="Two glycans.")
    if pid == "PID:0000110" and role == "monitoring":
        # empty final channel: the pipeline must fall back to the reasoning text
        return _llm("", reasoning="A2F bisect N-glycan rises over 2 years in serum of MASLD patients.")
    if pid == "PID:0000110":
        return _llm("A2F bisect N-glycan increases with fibrosis in serum. bisecting GlcNAc is elevated "
                    "in F3/4 serum and detected in HepG2 cells.", reasoning="Diagnostic.")
    if pid == "PID:0000204":
        return _llm("branched N-glycan of IgG differs in advanced endometriosis.")
    if pid == "PID:0001038":
        return _llm("A3F on ceruloplasmin is elevated in NASH patients (MALDI-TOF MS).")
    raise AssertionError(pid)


def _structure(pid: str, system: str, user: str) -> Dict[str, Any]:
    t = driver.CURRENT.get("_re_text", "")
    asked = json.loads(re.search(r"<ENTITIES>\n(.*?)\n</ENTITIES>", user, re.DOTALL).group(1))
    label = re.search(r"Convert the verbal (\S+) biomarker", system).group(1)
    if pid == "PID:0003552":
        if asked == ["sialyl Lewis x"] or asked == ["Sialyl Lewis X"]:
            return _j({"relations": [_rel("Garbage glycan", "liver cirrhosis", "decreased", "serum", [])]})
        return _j({"relations": [
            _rel("monosialylated glycan", "hepatocellular carcinoma", "increased", None,
                 [_sid(t, "Both assays were used"), _sid(t, "areas under the ROC"), "x"],
                 protein_name="alpha-fetoprotein", measurement_method=["IEF-Western blot", "GISA"],
                 metrics=[{"name": "AUC", "value": 0.81, "raw": "0.81 (0.70-0.92)", "extra": 1}],
                 role_annotations={"target_condition": "HCC", "diagnostic_task": "presence_absence",
                                   "comparison_group": "liver cirrhosis"}),
            _rel("sialyl\u2011Lex", "liver cirrhosis", "decreased", "serum", [_sid(t, "msAFP percentages")],
                 species="human", role_annotations={"target_condition": "LC", "diagnostic_task": None,
                                                     "comparison_group": None}),
        ]}, reasoning="structured")
    if pid == "PID:0000110" and label == "monitoring":
        return _j({"relations": [
            _rel("A2F bisect N-glycan", "advanced liver fibrosis", "increased", "serum",
                 [_sid(t, "Serial measurements")], protein_name="IgA", is_multicomponent=False,
                 role_annotations={"repeated_measurement": "2 years", "monitored_entity": "fibrosis",
                                   "change_direction": "increase"}),
        ]})
    if pid == "PID:0000110":
        return _j({"relations": [
            _rel("A2F bisect N-glycan", "advanced liver fibrosis", "increased", "serum",
                 [_sid(t, "A2F bisect N-glycan in serum increased")], protein_name="IgA",
                 sample_preparation="PNGase F release", measurement_method=["MALDI-TOF MS"],
                 metrics=[{"name": "AUC", "value": 0.804, "raw": "AUC = 0.804"}],
                 role_annotations={"target_condition": "fibrosis", "diagnostic_task": "subtype_classification",
                                   "comparison_group": "F0/1"}),
            _rel("A2F bisect N-glycan", "advanced liver fibrosis", "increased", None,
                 [_sid(t, "neutral sum of bisecting"), _sid(t, "A2F bisect N-glycan in serum increased")],
                 measurement_method=["MALDI-TOF MS", "ELISA"], species="Homo sapiens",
                 role_annotations={"target_condition": None, "diagnostic_task": None, "comparison_group": None}),
            _rel("bisecting GlcNAc", "Metabolic dysfunction-associated steatotic liver disease", "increased", None,
                 [_sid(t, "Bisecting GlcNAc-carrying")], protein_name="complement C3",
                 role_annotations={"target_condition": "MASLD", "diagnostic_task": None, "comparison_group": None}),
            _rel("bisecting GlcNAc", "hepatic fibrosis stage", "associated", "HepG2",
                 [_sid(t, "HepG2 cells.")],
                 role_annotations={"target_condition": None, "diagnostic_task": None, "comparison_group": None}),
        ]})
    if pid == "PID:0000204":
        return _j({"relations": [_rel("triantennary glycan", "endometriosis", "increased", "serum", [0])]})
    if pid == "PID:0001038":
        return _j({"relations": [
            _rel("A3F", "nonalcoholic steatohepatitis", "increased", None, [999],
                 protein_name="ceruloplasmin", species="Homo sapiens", measurement_method=["MALDI-TOF MS"],
                 role_annotations={"target_condition": "NASH", "diagnostic_task": "presence_absence",
                                   "comparison_group": "NAFL"}),
        ]})
    raise AssertionError(pid)


def _adjudicate(user: str) -> Dict[str, Any]:
    queries = json.loads(user)["queries"]
    decisions = []
    for q in queries:
        accepted = None
        if q["type"] in ("glycan", "specimen") and q["candidates"]:
            accepted = q["candidates"][0]["entry"]
        decisions.append({"id": q["id"], "accepted_entry": accepted, "reason": "scripted"})
    return _j({"decisions": decisions})


def _validation(pid: str, user: str) -> Dict[str, Any]:
    rel = json.loads(user)["relations"][0]
    g, idx = rel["glycan_name"], rel["relation_index"]
    base = {"original_index": idx, "reason": "scripted"}
    if pid == "PID:0003552" and g == "monosialylated glycan":
        return _j({"relations": [{**base, "action": "keep"}]})
    if pid == "PID:0003552":
        return _j({"relations": [{**base, "action": "fix", "glycan_normalized": "sialyl Lewis X antigen",
                                  "specimen_fix": "plasma"}]})
    if pid == "PID:0000110" and idx == 0:
        return _j({"relations": [{**base, "action": "split", "split_biomarkers": [
            {"glycan_name": "A2F bisect N-glycan", "specimen": "serum"},
            {"glycan_name": "A2 bisect N-glycan", "glycan_id": None, "specimen": "blood plasma",
             "protein_name": "IgM"},
        ]}]})
    if pid == "PID:0000110" and idx == 1:
        return _llm("this is not JSON at all")
    if pid == "PID:0000110":
        return _j({"relations": [{**base, "action": "reject", "reason": "role evidence missing"}]})
    if pid == "PID:0001038":
        return _j({"relations": [{**base, "action": "fix", "specimen_fix": "serum"}]})
    return _j({"relations": [{**base, "action": "keep"}]})


def _section_filter(user: str) -> Dict[str, Any]:
    titles = json.loads(user)["section_titles"]
    return _j({"titles": [t for t in titles if t in ("INTRODUCTION", "MATERIALS AND METHODS")]})


def _summarizer(user: str) -> Dict[str, Any]:
    secs = json.loads(user)["sections"]
    return _j({"summarized_sections": {s["title"]: f"Summary of {s['title'].lower()}." for s in secs}},
              done_reason="length")


# ---------------------------------------------------------------------- non-LLM replies
def _semantic(request: Dict[str, Any]) -> Dict[str, Any]:
    files = {"bgsl_glycan_terms": "bgsl_terms.txt", "disease_ontology": "disease_ontology_v2.txt",
             "uberon_ontology": "uberon_terms.txt", "go_protein_complexes": "go_complex_terms.txt"}
    lines = [l.strip() for l in (WORKSPACE / files[request["collection"]]).read_text(encoding="utf-8").splitlines()
             if l.strip()]
    words = [w for w in re.split(r"\W+", request["query"].lower()) if len(w) > 3]
    hits = [l for l in lines if any(w in l.lower() for w in words)][:3] or lines[:3]
    return {"entries": hits}


def _http(request: Dict[str, Any]) -> Dict[str, Any]:
    url = request["url"]
    if "cellosaurus" in url and "HepG2" in url:
        body = {"Cellosaurus": {"cell-line-list": [{
            "accession-list": [{"type": "primary", "value": "CVCL_0027"}],
            "name-list": [{"type": "identifier", "value": "Hep-G2"}, {"type": "synonym", "value": "HepG2"}]}]}}
        return {"status_code": 200, "text": json.dumps(body)}
    if "uniprot" in url and "ceruloplasmin" in (request["params"] or {}).get("query", ""):
        return {"status_code": 200, "text": "Entry\tProtein names\tGene Names\n"
                                            "P00450\tCeruloplasmin (EC 1.16.3.1) (Ferroxidase)\tCP\n"}
    return {"status_code": 200, "text": "Entry\tProtein names\tGene Names\n" if "uniprot" in url
            else json.dumps({"Cellosaurus": {"cell-line-list": []}})}


def _entrez(request: Dict[str, Any]) -> Dict[str, Any]:
    kw = request["kwargs"]
    if request["fn"] == "efetch" and kw.get("db") == "pmc":
        return {"bytes_utf8": (FIXTURES / "pmc" / f"{kw['id']}.xml").read_text(encoding="utf-8")}
    raise AssertionError(f"unscripted Entrez call {request}")


# ---------------------------------------------------------------------- entry point
def respond(kind: str, request: Any) -> Any:
    if kind == "semantic":
        return _semantic(request)
    if kind == "http":
        return _http(request)
    if kind == "entrez":
        return _entrez(request)
    msgs: List[Dict[str, Any]] = request["messages"]
    system, user = msgs[0]["content"], msgs[-1]["content"]
    pid = driver.CURRENT["processing_id"]
    call = _call_type(system)
    if call == "screening":
        return _screening(pid)
    if call == "section_filter":
        return _section_filter(user)
    if call == "summarizer":
        return _summarizer(user)
    if call == "ner":
        return _ner(pid, user)
    if call == "role_id":
        return _role_id(pid, user)
    if call == "describe":
        return _describe(pid, system)
    if call == "structure":
        return _structure(pid, system, user)
    if call == "adjudicate":
        return _adjudicate(user)
    return _validation(pid, user)
