"""N01 — abstract screener: deterministic lexicon score + one LLM relevance call."""
from __future__ import annotations

import re
from typing import Dict

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from carbocurator.state import AgentState
from carbocurator.prompts import SCREENING_SYS_PROMPT
from carbocurator.console import _print_msg
from carbocurator.nodes._call import invoke_and_parse
from carbocurator.models import screening_model


def feature_scorer(title: str, abstract: str, metadata: dict) -> Dict[str, any]:
    
    JOURNALS_EXCL = ["MAbs", "Bioeng Transl Med", "J Biol Eng",
                           "J Biosci Bioeng", "Cell Mol Bioeng", 
                           "ACS Biomater Sci Eng", "Biotechnol Bioeng"]
    
    LEXICON_EXCL = ["MAb", "MAbs", "monoclonal antibody", "monocloncal antibodies",
                        "bioengineered", "bioengineering", "engineered",
                        "mutagenesis", "vaccine development", "workflow"]
    
    LEXICON_INCL = ["glycome", "N-glycome", "O-glycome", "mass spectrometry", "MS/MS",
                    "lectin array", "lectin arrays", "liquid chromatography",
                    "biomarker", "biomarkers"]
    
    features = {"journal_excl": [], "lexicon_excl": [], "lexicon_incl": [], "doc_len": 1, "score": 0} ###
    
    # Check journal abbreviation
    journal_abbr = metadata.get("journal_abbr", "")
    if journal_abbr in JOURNALS_EXCL:
        features["journal_excl"].append(journal_abbr)
    
    # Concat all text fields, then search for rel/irrel words
    concat_str = " ".join([title, abstract] + 
                         metadata.get("keywords", []) + 
                         metadata.get("mesh_names", []) + 
                         metadata.get("chemical_names", []) + [" "])

    for word in LEXICON_EXCL:
        # Escape special characters; create word boundary pattern
        pattern = r'\b' + re.escape(word) + r'\b'
        if re.search(pattern, concat_str, re.IGNORECASE):
            features["lexicon_excl"].append(word)
    
    for word in LEXICON_INCL:
        pattern = r'\b' + re.escape(word) + r'\b'
        if re.search(pattern, concat_str, re.IGNORECASE):
            features["lexicon_incl"].append(word)
    
    features["doc_len"] = len(concat_str)
    
    # Calculate confidence score (0 to 1) for article relevance
    num_incl = len(features["lexicon_incl"])
    num_excl = len(features["lexicon_excl"])
    doc_len = features["doc_len"]
    
    if features["journal_excl"]:
        features["score"] = -1.0
    else:
        # Normalized log transformed score
        from math import log
        Sc = max(0, (num_incl * 0.75 - num_excl) / doc_len)
        Kn = 150000
        score = log(1 + Sc * Kn) / log(1 + Kn)
        features["score"] = score
    
    return features


# N01 — Abstract Screener
def node_n01_screener(state: AgentState) -> AgentState:
    _print_msg("INFO", "Running N01: Abstract Screener")
    
    # Read from state
    title = state["doc"]["title"]
    abstract = state["doc"]["abstract"]
    metadata = state["doc"].get("metadata", {})
    
    # Handle missing abstract
    if abstract is None or abstract.strip() == "":
        new_messages = [AIMessage(content="Node_n01. Missing abstract text for screening.")]
        node_n01_output = {
            "screening": {
                "decision": "IRRELEVANT",
                "reason": "No abstract text provided.",
            },
            "messages": new_messages
        }
        return node_n01_output
    
    # Deterministic feature scoring
    features = feature_scorer(title, abstract, metadata)
    score = features.get("score", 0)

    # Invoke LLM
    sm = SystemMessage(content=SCREENING_SYS_PROMPT)
    hm = HumanMessage(content=f"Title:\n{title}\n\nAbstract:\n{abstract}")
    resp, new_messages, new_reasonings, output_json, log = invoke_and_parse(sm, hm, screening_model, node_id="n01")
    llm_logs = [log]

    # Extract output_json fields; override LLM's RELEVANT decision if feature score is -1
    if "decision" in output_json:
        decision = output_json["decision"] if score != -1 else "IRRELEVANT (overridden)"
    else:
        new_messages.append(AIMessage(content="Node_n01. ERROR: Missing field 'decision' in LLM output"))
        decision = "IRRELEVANT"
        
    reason = output_json.get("reasoning", "[ERROR]")
    study_type = output_json.get("study_type", "[ERROR]")
    needs_fulltext = output_json.get("needs_fulltext", False)
    
    # build node output: screening
    screening = {
        "decision": decision,
        "reason": reason,
        "study_type": study_type,
        "flags": {"needs_fulltext": bool(needs_fulltext)},
        "confidence": float(score),
    }
    
    # build output
    node_n01_output = {
        "screening": screening,
        "flags": {"needs_fulltext": bool(needs_fulltext)},
        "tags": {"lexicon_hits": features},
        "messages": new_messages, "reasonings": new_reasonings,
        "llm_logs": llm_logs,
    }

    return node_n01_output
