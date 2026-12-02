"""Unit tests for the deterministic parts: routers, initial state, reducers, parsing, corpus indexing,
evidence lookup, run registry."""
import json
import operator

import pytest

from carbocurator.llm.parse import EmptyResponseError, extract_json
from carbocurator.registry import line_hash_check, update_curated_status, validate_schema
from carbocurator.schemas import INPUT_SCHEMA
from carbocurator.state import build_agent_state_from_input_obj
from carbocurator.text.corpus import (
    assemble_summarized_fulltext_for_ner, build_index_lookup, count_chars_per_section,
    find_evidence_entry, index_by_global, index_corpus,
)

ARTICLE = {"processing_id": "PID:1", "pmid": "1", "pmcid": "99", "title": "T", "abstract": "A.",
           "keywords": ["k"], "mesh_names": [], "chemical_names": [], "journal_abbr": "J"}


# ------------------------------------------------------------------ routers (graph transitions)
@pytest.fixture(scope="module")
def graph():
    return pytest.importorskip("carbocurator.graph")


@pytest.mark.parametrize("decision,needs,route", [
    ("IRRELEVANT", True, "DISCARD"),
    ("IRRELEVANT (overridden)", False, "DISCARD"),
    ("RELEVANT", True, "FULLTEXT"),
    ("RELEVANT", False, "ABSTRACT_ONLY"),
])
def test_router_after_screener(graph, decision, needs, route):
    state = {"screening": {"decision": decision, "flags": {"needs_fulltext": needs}}}
    assert graph.cond_after_screener(state) == route


def test_router_after_screener_defaults_to_discard(graph):
    assert graph.cond_after_screener({}) == "DISCARD"


@pytest.mark.parametrize("mode,route", [("fulltext", "SUCCESS"), ("chunked", "SUCCESS"),
                                         ("abstract", "FALLBACK"), (None, "FALLBACK")])
def test_router_after_retrieval(graph, mode, route):
    flags = {} if mode is None else {"text_mode": mode}
    assert graph.cond_after_retrieval({"flags": flags}) == route


def test_router_after_relation_extraction(graph):
    assert graph.cond_after_re({"candidates": {"relations": [{"glycan": "x"}]}}) == "HAVE"
    assert graph.cond_after_re({"candidates": {"relations": []}}) == "NONE"
    assert graph.cond_after_re({}) == "NONE"


def test_graph_has_the_documented_nodes(graph, tmp_path):
    app = graph.build_graph(tmp_path)
    assert set(app.get_graph().nodes) == {
        "__start__", "__end__", "N01_AbstractScreener", "N02_FullTextRetrieval", "N03_FullTextNER",
        "N03a_AbstractOnlyNER", "N04_FullTextRE", "N04a_AbstractOnlyRE", "N05_OntologyMapper",
        "N06_ValidateRefine", "N07_Exporter"}


# ------------------------------------------------------------------ initial state + reducers
def test_initial_state_is_pinned():
    s = build_agent_state_from_input_obj(ARTICLE, ingest_hash="h", article_index=3)
    # flags is exported verbatim: its keys AND their order are part of the output contract
    assert list(s["flags"].items()) == [("has_pmcid", True), ("can_use_fulltext", False),
                                        ("needs_fulltext", False), ("discard", False),
                                        ("text_mode", "abstract"), ("fulltext_license", None)]
    assert s["ids"] == {"processing_id": "PID:1", "pmid": "1", "pmcid": "99"}
    assert s["provenance"] == {"ingest_hash": "h", "article_index": 3}
    assert s["doc"]["metadata"]["keywords"] == ["k"] and s["doc"]["metadata"]["mesh_uid"] is None
    assert s["candidates"] == {"entities": [], "relations": []}
    assert [m.content for m in s["messages"]] == ["You are a biomedical text mining agent."]


def test_dict_reducer_merges_partial_updates_in_key_order():
    flags = build_agent_state_from_input_obj(ARTICLE, ingest_hash="h")["flags"]
    merged = operator.or_(flags, {"text_mode": "fulltext", "new": 1})
    assert list(merged)[-1] == "new" and merged["text_mode"] == "fulltext" and merged["discard"] is False


# ------------------------------------------------------------------ parsing
@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('noise before {"a": {"b": 2}} noise after', {"a": {"b": 2}}),
])
def test_extract_json(text, expected):
    assert extract_json(text) == expected


@pytest.mark.parametrize("text,exc", [("", EmptyResponseError), ("```\n```", EmptyResponseError),
                                      ("[1, 2]", ValueError), ("no json here", json.JSONDecodeError)])
def test_extract_json_rejects(text, exc):
    with pytest.raises(exc):
        extract_json(text)


# ------------------------------------------------------------------ corpus indexing
DOC = {
    "Title": "Glycan study.",
    "Abstract": {"title": "", "content": ["First sentence. Second one, e.g. with 3.5 units."]},
    "Results": {"title": "Results", "content": [
        {"title": "Cohort", "content": ["Serum was taken. Values rose."]}]},
}


def test_index_corpus_assigns_global_ids_sections_and_offsets():
    idx = index_corpus(DOC)
    assert list(idx) == ["<S:0>@TITLE", "<S:1>@ABSTRACT", "<S:2>@ABSTRACT", "<S:3>@RESULTS", "<S:4>@RESULTS"]
    assert idx["<S:2>@ABSTRACT"]["sentence"] == "Second one, e.g. with 3.5 units."
    r = idx["<S:3>@RESULTS"]
    assert (r["subheading"], r["global_index"], r["char_start"]) == ("Cohort", 3, len("Cohort\n"))
    assert count_chars_per_section(idx)["ABSTRACT"]["section"] == "ABSTRACT"


def test_assembled_text_tags_sentences_and_uses_summaries():
    idx = index_corpus(DOC)
    text = assemble_summarized_fulltext_for_ner("T", idx, ["ABSTRACT", "RESULTS"], {"RESULTS": "Summary."})
    assert text.startswith("<TITLE>T</TITLE>\n\n")
    assert "<S:1>First sentence.</S:1> <S:2>" in text
    assert "<SECTION:RESULTS>\nSummary.\n</SECTION:RESULTS>" in text


def test_evidence_lookup_by_key_then_by_index():
    idx = index_corpus(DOC)
    by_global = index_by_global(idx)
    assert find_evidence_entry({"locator_key": "<S:3>@RESULTS"}, idx, by_global) == (idx["<S:3>@RESULTS"], "key")
    assert find_evidence_entry({"sentence_index": 4}, idx, by_global) == (idx["<S:4>@RESULTS"], "index")
    assert find_evidence_entry({"global_index": 99}, idx, by_global) == (None, "index")
    assert find_evidence_entry({}, idx, by_global) == (None, None)
    assert build_index_lookup(idx)[4] == ("<S:4>@RESULTS", idx["<S:4>@RESULTS"])


# ------------------------------------------------------------------ run registry
def test_registry_processes_then_skips_identical_line(tmp_path):
    lst = tmp_path / "curated_list.jsonl"
    line = json.dumps(ARTICLE)
    first = line_hash_check(line, lst)
    assert first["action"] == "process" and first["record_index"] == 0
    assert update_curated_status("PID:1", "1", lst, "completed", ingest_hash=first["ingest_hash"])
    assert line_hash_check(line, lst)["action"] == "skip"
    assert line_hash_check(line.replace('"T"', '"T2"'), lst)["action"] == "process"   # changed content


def test_input_schema_validation():
    assert validate_schema(ARTICLE, INPUT_SCHEMA) == "valid"
    assert validate_schema({"processing_id": "x"}, INPUT_SCHEMA) == "invalid"
