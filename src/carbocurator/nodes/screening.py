"""N01 — abstract screener: deterministic lexicon score + one LLM relevance call."""


from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from carbocurator.states import AgentState
from carbocurator.prompts import SCREENING_SYS_PROMPT
from carbocurator.utils import _print_msg, invoke_and_parse, feature_scorer
from carbocurator.models import screening_model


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
