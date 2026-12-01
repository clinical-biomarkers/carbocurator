"""Unit tests for the per-role curation layer and deterministic helpers.

These exercise pure logic (no LLM, no network): role schema selection, glycan-term hygiene,
the cell-line heuristic, and post-parse normalization — including the smart-quote case that
previously corrupted JSON when normalization ran before parsing.
"""

import json

import jsonschema
import pytest

from carbocurator import roles, schemas, ontology
from carbocurator.text import normalize as utils_norm
from carbocurator.nodes import validation as utils_val


# --------------------------------------------------------------------------- roles / schemas

def test_all_roles_have_schema_with_required_keys():
    for role in roles.ROLE_LIST:
        sch = schemas.build_structure_schema(role)
        jsonschema.Draft7Validator.check_schema(sch)
        req = sch["properties"]["relations"]["items"]["properties"]["role_annotations"]["required"]
        assert req == roles.role_required_keys(role)
        assert req, f"role {role} has no required fields"


def test_role_schema_rejects_missing_required_annotation():
    sch = schemas.build_structure_schema("predictive")
    good = {"relations": [{
        "glycan": "sLeA", "disease": "colorectal cancer", "change": "increased",
        # every carried field is required-but-nullable, so a valid payload emits all of them
        "specimen": "serum", "specimen_annotation": None, "sample_preparation": None,
        "species": "human", "protein_name": None, "measurement_method": [], "metrics": [],
        "is_multicomponent": False,
        "evidence_sentence_indexes": [3],
        "role_annotations": {
            "medical_product_or_exposure_agent": "anti-EGFR", "effect_type": "favorable",
            "effect_endpoint": "PFS", "biomarker_defined_group": "sLeA-high",
            "comparator_biomarker_group": "sLeA-low", "treated_or_exposed_group": "anti-EGFR arm",
            "interaction_claim": "significant biomarker×treatment interaction",
        },
    }]}
    jsonschema.validate(good, sch)  # passes
    bad = json.loads(json.dumps(good))
    del bad["relations"][0]["role_annotations"]["effect_type"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, sch)


def test_role_aliases_map_to_canonical():
    assert roles.canonical_role("risk") == "susceptibility"
    assert roles.canonical_role("pharmacodynamic") == "response"
    assert roles.canonical_role("PROGNOSTIC") == "prognostic"
    assert roles.canonical_role("nonsense") is None


# --------------------------------------------------------------------------- glycan hygiene

def test_bare_adjective_becomes_glycan_noun_phrase():
    assert ontology.normalize_glycan_term("sialylated") == "sialylated glycan"
    assert ontology.normalize_glycan_term("branched") == "branched glycan"
    # process noun and real motif names are left untouched
    assert ontology.normalize_glycan_term("galactosylation") == "galactosylation"
    assert ontology.normalize_glycan_term("sialyl Lewis A") == "sialyl Lewis A"


def test_cell_line_heuristic():
    for name in ["HEK293", "A549", "MCF-7", "PC-3", "HeLa cell line", "SW480"]:
        assert ontology.looks_like_cell_line(name), name
    for name in ["serum", "breast", "cerebrospinal fluid", "liver"]:
        assert not ontology.looks_like_cell_line(name), name


def test_entry_parsers():
    entry = "term: core-fucosylated glycan | bgsl_id: bGSL:abc-123 | abbreviations: CF"
    assert ontology.parse_bgsl_entry(entry)["mapped_id"] == "bGSL:abc-123"
    assert ontology.parse_bgsl_entry(entry)["ontology"] == "bGSL"
    assert ontology.parse_doid_entry("Breast cancer (DOID:1612) is ...")["mapped_id"] == "DOID:1612"
    assert ontology.parse_obo_entry("Blood serum (UBERON:0001977) - ...")["mapped_id"] == "UBERON:0001977"
    assert ontology.parse_obo_entry("Lymphocyte (CL:0000542) - ...")["mapped_id"] == "CL:0000542"


def test_bgsl_name_not_polluted_by_description_parenthesis():
    # bGSL descriptions contain "(...)"; the preferred name is the whole `term:` field value,
    # never truncated at a parenthesis buried in a later field.
    entry = ("term: Tn antigen | bgsl_id: bGSL:25e2c658 | exact_synonyms: Tn | "
             "description: an N-acetyl-D-galactosamine (GalNAc) with alpha-configuration")
    assert ontology._split_name(entry) == "Tn antigen"
    assert ontology.parse_bgsl_entry(entry)["mapped_name"] == "Tn antigen"


def test_bgsl_exact_dict_indexes_term_and_exact_synonyms_only():
    # Only the term and its exact synonyms may assign an id deterministically. Abbreviations
    # and broad/narrow/related synonyms are not equivalents, so they must not be indexed.
    line = ("term: Lewis x | bgsl_id: bGSL:1 | exact_synonyms: Le(x); CD15 | abbreviations: LeX | "
            "broad_synonyms: fucosylated glycan | narrow_synonyms: sialyl Lewis x | "
            "related_synonyms: Lewis y | description: a fucosylated motif")
    d = ontology._build_exact_dict("bgsl", [line])
    assert set(d) == {"lewis x", "le(x)", "cd15"}


def test_bgsl_field_reads_by_name_not_position():
    line = "term: Gb3 | bgsl_id: bGSL:2 | narrow_synonyms: Gb3Cer"
    assert ontology._bgsl_field(line, "term") == "Gb3"
    assert ontology._bgsl_field(line, "narrow_synonyms") == "Gb3Cer"
    assert ontology._bgsl_field(line, "exact_synonyms") == ""


# --------------------------------------------------------------------------- normalization

def test_normalize_parsed_strings_fixes_smart_quotes_in_values():
    obj = {"reason": "the glycan “increased” in patients’ serum", "n": 5, "ok": True}
    out = utils_norm.normalize_parsed_strings(obj)
    assert out["reason"] == 'the glycan "increased" in patients\' serum'
    assert out["n"] == 5 and out["ok"] is True  # non-strings untouched


def test_normalization_must_run_after_parse_not_before():
    # A realistic messy value containing smart quotes. Normalizing the RAW envelope first would
    # turn the curly quotes delimiting nothing... but crucially, ASCII-izing quotes inside the
    # envelope is what broke json.loads previously. Post-parse normalization is always safe.
    raw = json.dumps({"note": "shows “association”"}, ensure_ascii=False)
    parsed = json.loads(raw)  # parses fine because the smart quotes are inside a JSON string
    out = utils_norm.normalize_parsed_strings(parsed)
    assert out["note"] == 'shows "association"'


def test_normalize_collapses_whitespace_and_zero_width():
    out = utils_norm.normalize_parsed_strings({"x": "a​ b\n\n c"})
    assert out["x"] == "a b c"


# --------------------------------------------------------------- N04 post-processing


@pytest.fixture(scope="module")
def graph_mod():
    """Node helpers under test (imported lazily: node modules build model handles at import)."""
    import types
    rel = pytest.importorskip("carbocurator.nodes.relations")
    ret = pytest.importorskip("carbocurator.nodes.retrieval")
    return types.SimpleNamespace(
        _backfill_specimen_from_evidence=rel._backfill_specimen_from_evidence,
        _FLUID_SPECIMEN_SURFACES=rel._FLUID_SPECIMEN_SURFACES,
        _merge_role_relations=rel._merge_role_relations,
        _has_article_body=ret._has_article_body,
    )


@pytest.mark.parametrize("evidence,expected", [
    ("Serum IgG galactosylation was decreased in RA patients.", "serum"),
    ("Levels were measured in plasma samples from 120 patients.", "plasma"),
    ("Peripheral blood was collected at baseline.", "peripheral blood"),
    ("Blood serum samples were analysed.", "blood serum"),
    # two different fluids -> no way to tell which one was measured
    ("We measured the marker in serum and in cerebrospinal fluid.", None),
    # organ names are never recovered: they sit inside disease names far too often
    ("Tumour tissue from the liver showed increased sialylation.", None),
    ("", None),
])
def test_specimen_backfill_recovers_only_unambiguous_fluids(graph_mod, evidence, expected):
    assert graph_mod._backfill_specimen_from_evidence([evidence]) == expected


def test_specimen_backfill_surfaces_are_all_resolvable(graph_mod):
    # Every backfill surface must be an alias, otherwise a recovered specimen would arrive
    # at N05 with no id — which is the hole the backfill exists to close.
    for surface in graph_mod._FLUID_SPECIMEN_SURFACES:
        assert surface in ontology.SPECIMEN_ALIASES, surface


def test_merge_folds_specimenless_relation_into_specimen_bearing_sibling(graph_mod):
    base = {"glycan": "Lewis x", "disease": "colorectal cancer", "change": "increased",
            "specimen": "serum", "biomarker_role": ["diagnostic"],
            "role_annotations": {"diagnostic": {"target_condition": "CRC"}},
            "evidence_sentence_indexes": [3]}
    orphan = {"glycan": "Lewis x", "disease": "colorectal cancer", "change": "increased",
              "specimen": None, "biomarker_role": ["prognostic"],
              "role_annotations": {"prognostic": {"existing_condition": "CRC"}},
              "evidence_sentence_indexes": [7]}
    out = graph_mod._merge_role_relations([base, orphan])
    assert len(out) == 1
    assert sorted(out[0]["biomarker_role"]) == ["diagnostic", "prognostic"]
    assert sorted(out[0]["role_annotations"]) == ["diagnostic", "prognostic"]
    assert out[0]["specimen"] == "serum"
    assert out[0]["evidence_sentence_indexes"] == [3, 7]


def test_merge_keeps_distinct_specimens_apart(graph_mod):
    a = {"glycan": "Lewis x", "disease": "crc", "change": "increased", "specimen": "serum",
         "biomarker_role": ["diagnostic"], "role_annotations": {}, "evidence_sentence_indexes": []}
    b = dict(a, specimen="tissue", biomarker_role=["prognostic"])
    assert len(graph_mod._merge_role_relations([a, b])) == 2


def test_dedup_unions_roles_and_annotations():
    a = {"glycan_id": "bGSL:1", "disease_id": "DOID:1", "direction": "increased",
         "specimen": {"mapped_id": "UBERON:0001977"}, "species_id": "9606",
         "biomarker_role": ["diagnostic"], "role_annotations": {"diagnostic": {"x": 1}}}
    b = {**a, "biomarker_role": ["monitoring"], "role_annotations": {"monitoring": {"y": 2}},
         "is_multicomponent": True}
    out = utils_val._dedup_relations([a, b])
    assert len(out) == 1
    assert sorted(out[0]["biomarker_role"]) == ["diagnostic", "monitoring"]
    assert sorted(out[0]["role_annotations"]) == ["diagnostic", "monitoring"]
    assert out[0]["is_multicomponent"] is True


# --------------------------------------------------------- specimen suffix handling

def test_generic_sample_suffix_is_stripped_for_head_lookup():
    rx = ontology._RE_GENERIC_SAMPLE_SUFFIX
    assert rx.sub("", "prostate tissue") == "prostate"
    assert rx.sub("", "colon biopsies") == "colon"
    assert rx.sub("", "serum samples") == "serum"
    assert rx.sub("", "tissue microarray") == "tissue microarray"   # not a trailing suffix
    assert rx.sub("", "connective tissue") == "connective"          # head is not a key -> discarded


def test_exact_or_alias_does_not_fall_through_to_embeddings(monkeypatch):
    # _exact_or_alias must never trigger a vector search: it is the cheap retry after the
    # primary lookup already paid for one.
    def boom(*a, **k):  # pragma: no cover - only runs on regression
        raise AssertionError("semantic search must not be called here")
    monkeypatch.setattr(ontology, "_semantic", boom)
    assert ontology._exact_or_alias("uberon", "serum", ontology.SPECIMEN_ALIASES)
    assert ontology._exact_or_alias("uberon", "definitely-not-a-term", ontology.SPECIMEN_ALIASES) is None


# ------------------------------------------------- annotation triad (prompt/schema/variable)

RENAMED_OR_REMOVED = ("disease_annotation", "method_names", "cazy_enzyme")


def test_retired_fields_are_gone_from_every_schema():
    for role in roles.ROLE_LIST:
        props = schemas.build_structure_schema(role)["properties"]["relations"]["items"]["properties"]
        for dead in RENAMED_OR_REMOVED:
            assert dead not in props, f"{dead} still in {role} structure schema"
    split = (schemas.build_validation_schema()["properties"]["relations"]["items"]
             ["properties"]["split_biomarkers"]["items"]["properties"])
    assert "disease_annotation" not in split


def test_new_fields_present_in_every_role_schema():
    for role in roles.ROLE_LIST:
        props = schemas.build_structure_schema(role)["properties"]["relations"]["items"]["properties"]
        for key in ("specimen_annotation", "sample_preparation", "measurement_method"):
            assert key in props, f"{key} missing from {role} structure schema"


def test_every_prompt_named_field_is_required_but_nullable():
    """Grammar-constrained decoding omits optional properties outright.

    A field the prompt asks for but the schema leaves optional comes back null every time — that
    is measured, not theoretical. So each carried field must sit in `required`, and must accept
    null so the model can still answer "not stated".
    """
    carried = ("specimen", "specimen_annotation", "sample_preparation", "species",
               "protein_name", "measurement_method", "metrics")
    for role in roles.ROLE_LIST:
        item = schemas.build_structure_schema(role)["properties"]["relations"]["items"]
        for key in carried:
            assert key in item["required"], f"{key} not required in {role} schema"
        for key in ("specimen", "specimen_annotation", "sample_preparation", "species",
                    "protein_name"):
            assert "null" in item["properties"][key]["type"], f"{key} must stay nullable in {role}"


def test_structure_prompt_instructs_every_carried_field():
    # The triad: a field in the schema the prompt never names comes back empty (that is exactly
    # how species/protein/metrics were 0% before). Anything carried must be named in the prompt.
    from carbocurator import prompts
    for role in roles.ROLE_LIST:
        text = prompts.build_structure_prompt(role)
        for key in ("specimen", "specimen_annotation", "sample_preparation",
                    "measurement_method", "metrics", "species", "protein_name"):
            assert key in text, f"{key} not instructed in the {role} structure prompt"


def test_describe_prompt_asks_for_the_new_fields():
    # The structure step only ever sees the description, so the describe step has to elicit them.
    from carbocurator import prompts
    text = prompts.build_describe_prompt("diagnostic", ["Lewis x"])
    assert "how the sample was prepared" in text
    assert "instrument or assay" in text


def test_validator_prompt_covers_panel_membership():
    from carbocurator import prompts
    assert "is_multicomponent" in prompts.VALIDATION_SYS_PROMPT
    assert "ONE COMPONENT" in prompts.VALIDATION_SYS_PROMPT


def test_ner_prompt_carries_the_n_glycomics_rule():
    from carbocurator import prompts
    assert "<descriptor> N-glycan" in prompts.NER_ASSIST_SYS_PROMPT


def test_dedup_keeps_tumour_and_normal_tissue_apart():
    # Same glycan, same disease, same organ — but tumour vs adjacent normal are different claims.
    base = {"glycan_id": "bGSL:1", "disease_id": "DOID:1", "direction": "increased",
            "species_id": "9606", "biomarker_role": ["diagnostic"], "role_annotations": {}}
    tumour = {**base, "specimen": {"mapped_id": "UBERON:0000310", "annotation": "tumor"}}
    normal = {**base, "specimen": {"mapped_id": "UBERON:0000310", "annotation": None}}
    assert len(utils_val._dedup_relations([tumour, normal])) == 2
    assert len(utils_val._dedup_relations([tumour, dict(tumour)])) == 1


def test_absorb_fills_blanks_and_unions_lists_without_overwriting(graph_mod):
    host = {"glycan": "Lewis x", "disease": "crc", "change": "increased", "specimen": "serum",
            "biomarker_role": ["diagnostic"], "role_annotations": {"diagnostic": {}},
            "evidence_sentence_indexes": [1], "measurement_method": ["LC-MS/MS"],
            "protein_name": "IgG"}
    orphan = {"glycan": "Lewis x", "disease": "crc", "change": "increased", "specimen": None,
              "biomarker_role": ["monitoring"], "role_annotations": {"monitoring": {}},
              "evidence_sentence_indexes": [4], "measurement_method": ["lectin ELISA"],
              "sample_preparation": "IgG isolated from serum by protein G",
              "protein_name": "IgA"}
    out = graph_mod._merge_role_relations([host, orphan])
    assert len(out) == 1
    r = out[0]
    assert r["sample_preparation"] == "IgG isolated from serum by protein G"   # blank -> filled
    assert r["protein_name"] == "IgG"                                          # host wins conflict
    assert r["measurement_method"] == ["LC-MS/MS", "lectin ELISA"]             # lists unioned


# --------------------------------------------- invisible / typographic character hygiene

def test_typographic_hyphens_fold_to_ascii():
    for variant in ("branched N\u2010glycan", "branched N\u2011glycan", "branched N\u2012glycan",
                    "branched N\u2013glycan", "branched N\u2014glycan", "branched N\u2212glycan"):
        assert utils_norm._normalize_str(variant) == "branched N-glycan", repr(variant)


def test_soft_hyphen_is_deleted_not_folded():
    # U+00AD is an invisible line-break hint, so it must vanish rather than become "-".
    # Observed in the wild, and it silently lost the relation at N04.
    assert utils_norm._normalize_str("trig\u00adalactosylated N-glycan") == "trigalactosylated N-glycan"
    for zw in ("\u200b", "\u200c", "\u200d", "\ufeff"):
        assert utils_norm._normalize_str(f"Lewis{zw} x") == "Lewis x"


def test_contaminated_glycan_still_matches_its_ner_surface():
    # The N04 admission filter keys on this; a mismatch drops the whole relation.
    entity_norm = {utils_norm.normalize_lookup_key("trigalactosylated N-glycan"): "x"}
    assert utils_norm.normalize_lookup_key("trig\u00adalactosylated N-glycan") in entity_norm
    # hyphens fold to spaces in a lookup key (orthography only — exported values keep the hyphen)
    assert utils_norm.normalize_lookup_key("Branched N\u2011Glycan") == "branched n glycan"
    assert utils_norm.normalize_lookup_key("branched N-glycan") == "branched n glycan"
    assert utils_norm._normalize_str("branched N\u2011glycan") == "branched N-glycan"


def test_exact_dicts_are_keyed_the_same_way_queries_are():
    # A few bGSL/DOID entries carry a typographic hyphen in their own label; keying the dict
    # differently from the query would make those permanently unreachable by exact match.
    line = "term: keratan sulfate\u2013related glycan antigens | bgsl_id: bGSL:1"
    d = ontology._build_exact_dict("bgsl", [line])
    assert utils_norm.normalize_lookup_key("keratan sulfate-related glycan antigens") in d
    assert utils_norm.normalize_lookup_key("keratan sulfate\u2013related glycan antigens") in d


# ------------------------------------------------------ API result verification (no fuzzy match)

def test_api_verification_rejects_substring_hits():
    # The bug this guards: UniProt's protein_name: search is a SUBSTRING match, so "IgG" returned
    # the IgG *receptor* and "transferrin" the transferrin *receptor*. A record is acceptable only
    # when the query IS one of its own labels.
    labels = ontology._label_set(["IgG receptor FcRn large subunit p51"], ["FCGRT"])
    assert not ontology._verified("IgG", labels)
    assert ontology._verified("FCGRT", labels)
    assert ontology._verified("IgG receptor FcRn large subunit p51", labels)


def test_uniprot_tsv_name_splitting():
    names = ontology._split_uniprot_names("Alpha-1-acid glycoprotein 1 (AGP 1) (Orosomucoid-1) (OMD 1)")
    assert "Alpha-1-acid glycoprotein 1" in names and "AGP 1" in names and "Orosomucoid-1" in names


def test_cell_line_code_key_and_query_forms():
    assert ontology._code_key("A-549") == ontology._code_key("A549") == "a549"
    # Cellosaurus only retrieves CVCL_0023 under "A-549", so the conventional spelling is tried
    assert "A-549" in ontology._cell_line_query_forms("A549")
    assert "MCF7" in ontology._cell_line_query_forms("MCF-7")
    assert ontology._cell_line_query_forms("HeLa")[0] == "HeLa"


def test_protein_aliases_are_well_formed():
    import re as _re
    for surface, (name, ident, onto_name) in ontology.PROTEIN_ALIASES.items():
        assert surface == surface.lower(), surface
        assert onto_name in ("UniProt", "GO"), surface
        pattern = r"^GO:\d{7}$" if onto_name == "GO" else r"^[A-NR-Z][0-9][A-Z0-9]{3}[0-9]$|^[OPQ][0-9][A-Z0-9]{3}[0-9]$"
        assert _re.match(pattern, ident), f"{surface} -> {ident}"


def test_go_complex_entries_parse():
    entry = "term: IgG immunoglobulin complex | go_id: GO:0071735 | exact_synonyms: IgG complex"
    parsed = ontology.parse_go_entry(entry)
    assert parsed["mapped_id"] == "GO:0071735"
    assert parsed["mapped_name"] == "IgG immunoglobulin complex"
    assert parsed["ontology"] == "GO"
    assert set(ontology._build_exact_dict("go_complex", [entry])) == {
        "igg immunoglobulin complex", "igg complex"}


def test_bgsl_synonym_of_an_entity_is_admitted_not_dropped():
    # The structure model may write a bGSL exact synonym instead of the NER surface form.
    # Both must resolve to the same bGSL term, which is what makes the recovery exact-only.
    a = ontology.resolve_glycan("bisecting GlcNAc")
    b = ontology.resolve_glycan("bisecting N-acetylglucosamine")
    assert a["match_type"] == b["match_type"] == "exact"
    assert a["mapped_id"] == b["mapped_id"] is not None


def test_greek_and_accent_folding_in_lookup_keys():
    K = utils_norm.normalize_lookup_key
    assert K("\u03b1-1-antitrypsin") == K("alpha-1-antitrypsin")
    assert K("haptoglobin-\u03b2 chain") == K("haptoglobin-beta chain")
    assert K("Sj\u00f6gren") == K("Sjogren")
    assert K("H\u2082O") == K("H2O")
    # exported values must NOT be rewritten — only the key folds
    assert utils_norm._normalize_str("\u03b1-1-antitrypsin") == "\u03b1-1-antitrypsin"


def test_alias_tables_are_rekeyed_so_hyphenated_entries_are_reachable():
    # The tables are hand-written with ordinary spelling while queries arrive folded; without
    # re-keying, every hyphenated alias ("covid-19") would be dead weight.
    for table in (ontology.DISEASE_ALIASES, ontology.SPECIMEN_ALIASES,
                  ontology.SPECIES_ALIASES, ontology.PROTEIN_ALIASES):
        for k in table:
            assert k == utils_norm.normalize_lookup_key(k), k
    assert utils_norm.normalize_lookup_key("COVID-19") in ontology.DISEASE_ALIASES
    assert utils_norm.normalize_lookup_key("\u03b1-1-acid glycoprotein") in ontology.PROTEIN_ALIASES


def test_protein_resolution_returns_a_typed_ontology():
    # protein_id is either a UniProt accession or a GO complex id; the export must say which,
    # and every tier must populate it (this was set in N05 but dropped before the export once).
    for surface, expect in (("haptoglobin", "UniProt"), ("IgG", "GO")):
        r = ontology.resolve_protein(surface, "Homo sapiens")
        assert r["status"] == "matched" and r["ontology"] == expect, (surface, r)


# ------------------------------------------- adjudicated ids are validated against the source

def test_canonicalize_repairs_or_refuses_adjudicated_ids():
    """The adjudicator echoes the entry text back, and re-emission is lossy.

    All four inputs below were produced by a real run. A fabricated id must be refused outright:
    a wrong identifier in a published dataset is worse than a blank one.
    """
    # a UUID with a whole group dropped — recovered through the name index
    c = ontology.canonicalize("glycan", "bGSL:bc2960cd-1dab-5ae3-9b4d46d7c292", "sialyl Tn antigen")
    assert c["mapped_id"] == "bGSL:bc2960cd-1dab-5ae3-9b36-9b4d46d7c292"
    # name and id naming different terms — the file wins
    c = ontology.canonicalize("glycan", "bGSL:2d94b307-f191-4a93-b3d3-aed2a711a25f", "FA4F1G4S4")
    assert c["mapped_name"] == "FA4G4S4"
    # a DOID entry whose reformatting defeated name splitting
    c = ontology.canonicalize("disease", "DOID:2152", "Ovary epithelial cancer (DOID:2152) is an ...")
    assert c["mapped_name"] == "Ovary epithelial cancer"
    # an id that exists nowhere, with no recoverable name -> refused, not passed through
    c = ontology.canonicalize("glycan", "bGSL:0000-not-real", "not a term in any lexicon")
    assert c["mapped_id"] is None and c["mapped_name"] is None


def test_bodyless_pmc_record_is_not_treated_as_full_text(graph_mod):
    """PMC indexes many articles it does not host: efetch returns title/abstract/licence and no
    <body>. A successful fetch must not be mistaken for having the full text."""
    stub = {"TITLE": {"char": 87}, "ABSTRACT": {"char": 1957}, "LICENSE": {"char": 101}}
    assert not graph_mod._has_article_body(stub)
    assert not graph_mod._has_article_body({"TITLE": {"char": 50}, "ABSTRACT": {"char": 900}})
    real = dict(stub, RESULTS={"char": 12000}, DISCUSSION={"char": 8000})
    assert graph_mod._has_article_body(real)
    # a body section present but empty is still no body
    assert not graph_mod._has_article_body(dict(stub, RESULTS={"char": 0}))
