"""N03 / N03a — glycan named-entity recognition (full text with section summaries, or abstract)."""

from typing import Any, Dict, List
import json
import re

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage

from carbocurator.state import AgentState
from carbocurator.prompts import (
    NER_ASSIST_SYS_PROMPT, SUMMARIZER_SYS_PROMPT, SECTION_FILTER_SYS_PROMPT,
)
from carbocurator.console import _print_msg
from carbocurator.nodes._call import invoke_and_parse
from carbocurator.text.corpus import build_index_lookup, index_corpus, assemble_summarized_fulltext_for_ner
from carbocurator.models import ner_model, mini_model, nano_model


# Safety limits (avoid runaway generations / context truncation)
NER_MAX_INPUT_CHARS = 1500000

# N03 — Full Text NER
def node_n03_fulltext_ner(state: AgentState) -> AgentState:
    _print_msg("INFO", "Running N03: Full Text NER")
    
    # Retrieve indexed corpus from state, get section titles
    corpus_indexed = state.get("corpus_indexed", {})
    section_titles = list(dict.fromkeys(v["section"] for v in corpus_indexed.values()))
    
    # LLM: decides which sections to summarize, access summarizer model, returns summarized_sections
    summarized_sections = {}

    # Step 1 — Filter section titles to summarize -> selected_titles
    selected_titles = []
    filt_sm = SystemMessage(content=(SECTION_FILTER_SYS_PROMPT))
    filt_hm = HumanMessage(content=json.dumps({"section_titles": section_titles}))
    
    filt_resp, filt_messages, filt_reasonings, filt_json, filt_log = invoke_and_parse(filt_sm, filt_hm, nano_model, node_id="n03_section_filter")
    llm_logs: List[Dict[str, Any]] = [filt_log]

    if isinstance(filt_json.get("titles"), list):
        selected_titles = [str(t) for t in filt_json.get("titles", [])]
    else:
        filt_messages.append(AIMessage(content="ERROR: Unexpected nano filter output format."))
        # Fallback: simple keyword filter
        kw = ("INTRO", "METHOD", "MATERIAL", "EXPERIMENT", "PROCEDURE")
        selected_titles = [t for t in section_titles if any(k in t.upper() for k in kw)]

    # Initialize message lists
    sum_messages: List[BaseMessage] = []
    sum_reasonings: List[BaseMessage] = []

    # Step 2 — Summarize selected sections with the mini model by pulling sentences from corpus_indexed
    if selected_titles:
        # Build 'per-section text' from sentences in corpus_indexed
        per_section_text = {}

        for title in selected_titles:
            sents = [v.get("sentence", "") for v in corpus_indexed.values() if v.get("section") == title]
            # Light length control
            joined = " ".join(s for s in sents if s).strip()
            per_section_text[title] = joined[:100000]  # cap to keep prompt manageable

        # If we have content, ask mini model to summarize per section
        if any(per_section_text.values()):
            # Prefer existing prompt if suitable; otherwise instruct JSON output
            sum_sm = SystemMessage(content=(SUMMARIZER_SYS_PROMPT))
            sum_payload = {"sections": [{"title": t, "text": per_section_text[t]} for t in selected_titles]}
            sum_hm = HumanMessage(content=json.dumps(sum_payload)[:100000])
            
            mini_resp, sum_messages, sum_reasonings, sum_json, sum_log = invoke_and_parse(sum_sm, sum_hm, mini_model, node_id="n03_section_summarizer")
            llm_logs.append(sum_log)

            if isinstance(sum_json.get("summarized_sections"), dict):
                summarized_sections = {str(k): str(v) for k, v in sum_json["summarized_sections"].items()}
            else:
                sum_messages.append(AIMessage(content="ERROR: Unexpected mini summarizer output format."))
                # Fallback: naive first-3-sentences summary
                for t, txt in per_section_text.items():
                    parts = re.split(r"(?<=[.!?])\s+", txt)
                    summarized_sections[t] = " ".join(parts[:3]).strip()
                    
    # Step 3 - Assemble full text for LLM with summarized sections + sentence IDs
    #   For sections in summarized_sections: replace with summary text (no sentence IDs)
    #   For all other sections: emit sentences with XML tags <S:n>sentence</S:n>    
    title = state["doc"]["title"]
    fulltext_for_ner = assemble_summarized_fulltext_for_ner(title, corpus_indexed, section_titles, summarized_sections)

    # Truncate if extremely long
    fulltext_for_ner = fulltext_for_ner[:NER_MAX_INPUT_CHARS]
    
    # Invoke NER model to extract glycan entities
    ner_sm = SystemMessage(content=NER_ASSIST_SYS_PROMPT)
    ner_hm = HumanMessage(content=fulltext_for_ner)

    entities: List[Dict[str, Any]] = []
    ner_resp, ner_messages, ner_reasonings, ner_json, ner_log = invoke_and_parse(ner_sm, ner_hm, ner_model, node_id="n03_ner")
    llm_logs.append(ner_log)
    
    glycans_list = ner_json.get("glycans", "ERROR")
    if glycans_list == "ERROR":
        ner_messages.append(AIMessage(content="ERROR: Missing 'glycans' field in NER output"))
        glycans_list = []

    # Build index lookup to map sentence_index back to sentence text
    index_lookup = build_index_lookup(corpus_indexed)

    for g in glycans_list:
        evidence_idx = g.get("evidence_sentence_index")
        evidence_sentence = None
        
        # Map evidence_sentence_index back to actual sentence text
        if evidence_idx is not None and evidence_idx in index_lookup:
            _, loc_entry = index_lookup[evidence_idx]
            evidence_sentence = loc_entry.get("sentence")
        
        ent = {
            "glycan_structure_term": g.get("glycan_structure_term", None),
            "non_structural_descriptor": g.get("non_structural_descriptor", None),
            "alignment": g.get("alignment", None),
            "aglycon": g.get("aglycon", None),
            "chemical_structure": g.get("chemical_structure", None),
            "evidence_sentence": evidence_sentence,
        }
        if ent["glycan_structure_term"]:
            entities.append(ent)

    # Deduplicate by glycan_structure_term (case-insensitive; matches the N03a abstract path)
    uniq, seen = [], set()
    for e in entities:
        key = (e["glycan_structure_term"] or "").strip().lower()
        if key not in seen:
            uniq.append(e)
            seen.add(key)
    
    cands = state.get("candidates", {}) or {}
    cands["entities"] = uniq

    new_messages: List[BaseMessage] = []
    for chunk in (filt_messages, sum_messages, ner_messages):
        new_messages.extend(chunk)

    new_reasonings: List[BaseMessage] = []
    for chunk in (filt_reasonings, sum_reasonings, ner_reasonings):
        new_reasonings.extend(chunk)
    node_n03_output = {
        "candidates": cands,
        "summarized_sections": summarized_sections,
        "messages": new_messages,
        "reasonings": new_reasonings,
        "llm_logs": llm_logs,
    }
    
    return node_n03_output

# N03a — Abstract Only NER
def node_n03a_abstract_ner(state: AgentState) -> AgentState:
    _print_msg("INFO", "Running N03a: Abstract Only NER")
    
    doc = state.get("doc", {})
    title = doc.get("title", "")
    abstract = doc.get("abstract", "")
   
    # Create a minimal doc structure for index_corpus
    abstract_doc = {
        "Title": title,
        "Abstract": abstract  # flat string will be tokenized
    }

    # Index abstract, recycle assemble_summarized_fulltext_for_ner
    abstract_indexed = index_corpus(abstract_doc)

    section_titles = list(dict.fromkeys(v["section"] for v in abstract_indexed.values())) # i.e. ["TITLE","ABSTRACT"]
    summarized_sections = {}
    fulltext_for_ner = assemble_summarized_fulltext_for_ner(title, abstract_indexed, section_titles, summarized_sections)
    

    # Invoke NER model
    sm = SystemMessage(content=NER_ASSIST_SYS_PROMPT)
    hm = HumanMessage(content=fulltext_for_ner[:12000])
    
    entities = []
    resp, ner_messages, ner_reasonings, ner_json, log = invoke_and_parse(sm, hm, ner_model, node_id="n03a_ner")
    llm_logs = [log]

    glycans_list = ner_json.get("glycans", "ERROR")
    if glycans_list == "ERROR":
        ner_messages.append(AIMessage(content="ERROR: Missing 'glycans' field in NER output"))
        glycans_list = []
    
    # Build index lookup to map sentence_index back to sentence text
    index_lookup = build_index_lookup(abstract_indexed)
    
    for g in glycans_list:
        evidence_idx = g.get("evidence_sentence_index")
        evidence_sentence = None
        
        # Map evidence_sentence_index back to actual sentence text
        if evidence_idx is not None and evidence_idx in index_lookup:
            _, loc_entry = index_lookup[evidence_idx]
            evidence_sentence = loc_entry.get("sentence")
        
        ent = {
            "glycan_structure_term": g.get("glycan_structure_term", ""),
            "non_structural_descriptor": g.get("non_structural_descriptor"),
            "alignment": g.get("alignment", "whole_structure"),
            "aglycon": g.get("aglycon", "other"),
            "chemical_structure": g.get("chemical_structure", None),
            "evidence_sentence": evidence_sentence,
        }
        if ent["glycan_structure_term"]:
            entities.append(ent)

    # Deduplicate
    uniq, seen = [], set()
    for e in entities:
        key = e["glycan_structure_term"].lower()
        if key not in seen:
            uniq.append(e)
            seen.add(key)

    cands = state.get("candidates", {}) or {}
    cands["entities"] = uniq
    
    node_n03a_output = {
        "candidates": cands,
        "corpus_indexed": abstract_indexed,
        "messages": ner_messages,
        "reasonings": ner_reasonings,
        "llm_logs": llm_logs,
    }
    
    return node_n03a_output
