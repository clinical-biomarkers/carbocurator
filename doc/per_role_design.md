# Workflow Design

Goal: supply **role-specific prompts & output schemas** according to the
biomarker role(s) inferred from the article.

## Architecture

The extraction path changes with the identified biomarker role:

    diagnostic · susceptibility · prognostic · predictive · response · safety · monitoring

`multicomponent` is an _architecture_ flag, not a route.  
Role is a **non-exclusive list**: one article can yield relations under
several roles. We therefore do **multi-pass** extraction gated by a role-ID step, rather than
single-best-role routing (the pre-session plan) or a shallow multi-tag on one shared prompt
(the collapsed version). Each LLM call stays simple and single-role - key consideration given
the small `gpt-oss:20b` model.

## Node flow

    N01 Screener        reject irrelevant, tag study_type + needs_fulltext (T/F)
    N02 Retrieval       PMC full text when needed
    N03/N03a NER        glycan entities, exclusion rules apply
    N04/N04a RE         ROLE-DRIVEN, three steps in one node:
        (1) role-ID     which of 7 roles are present + which glycans each + multicomponent
        (2) describe    per present role: role-specific guided questions (these are written to
                        cover that role's required fields, so the prose carries them)
        (3) structure   per present role: grammar-constrained JSON with that role's schema
    N05 Ontology        DETERMINISTIC (previously cancelled the LLM tool-calling loop): exact/alias -> semantic(top-k=8)
                        -> single bounded adjudication call for semantic-only hits. Role/type-aware
                        routing (alias -> uniprot -> GO complex; uberon vs CL vs cellosaurus;
                        disease-tissue -> nearest non-disease specimen + annotation).
                        No fuzzy match anywhere: every API hit is accepted only when the query IS
                        one of the record's own labels, never a substring of one.
    N06 Validate/Refine per-relation, role-aware; sees is_multicomponent so a panel COMPONENT is
                        judged on membership, not on whether it discriminates alone
    N07 Export          role_annotations subset per row

## Key rules

- Reject: animal/cell-line-model & biochemical (tissue/cell) studies; bioengineering of
  non-natural glycans/proteins/antibodies (unless the protein/antibody is a therapeutic/exposure
  agent); assay/pipeline-development papers; reviews (semantic, not string match).
- Glycans: exact (bGSL term + exact synonyms) -> semantic only (NO fuzzy). Adjectives become "<adj> glycan"
  (sialylated -> sialylated glycan). Glycan term carries no protein/tissue
  (asialotransferrin -> asialylated glycan + transferrin; Tn-MUC1 -> Tn antigen + MUC1).
- Undecipherable peak labels (GP20, IGP33) excluded at NER.
- Specimen must be tissue/organ/body-fluid/cell/cell-line; full form preferred
  (CSF -> cerebrospinal fluid); disease tissue -> nearest non-disease term + annotation
  (breast tumor -> breast + "tumor"); tissue microarray -> the specific tissue.
- Ontology matching never forces a match (null is allowed).
- Structure step batches all of a role's glycans into one call, then RE-ASKS individually for any
  component the batch dropped that the description does describe. Measured: the batched call
  returned 1/4, 4/4, 4/4 on a 4-component panel (tail-biased losses, the repetition-penalty
  signature), while always-per-glycan recovered 4/4 but filled fewer context fields (61% vs 73%)
  and invented variant spellings. Adaptive retry gets the recall without that cost.
- Every field the structure prompt names is required-but-nullable in the schema: grammar-constrained
  decoding omits optional properties, so an optional field the prompt asks for comes back empty.
- specimen carries the anatomy; a disease/state qualifier goes to specimen_annotation
  ("breast tumor" -> specimen "breast" + annotation "tumor").
- sample_preparation (collection -> measurement) and measurement_method (instrument/assay, never
  the statistical model) are pass-through annotations; sample_preparation is not QC-ed.
- Normalization of LLM output applied to parsed string values (post-parse), never to raw JSON.
- Bug-fix hygiene: replace a failed fix, do not stack fail-safes.

## Changed files (historical)

File names below are those of the per-role change; the modules have since moved (roles →
`src/carbocurator/roles/roles.yaml`, prompts → `src/carbocurator/prompts/templates/`, utils split into
`text/`, `registry.py`, `nodes/`; see REFACTOR_NOTES.md).


- `roles.py` NEW — ROLE_SPECS (definition, guided questions, required/optional fields) + prompt/schema builders
- `prompts.py` screening/NER hardening; ontology adjudication sub-prompts; role-shared RE preamble
- `schemas.py` per-role structure schema builder
- `states.py` biomarker_role: List[str]; role_annotations; is_multicomponent
- `ontology.py` NEW — deterministic resolvers (replaced the former LLM tool-calling module); top-k=8; routing
- `graph.py` role-driven N04/N04a; deterministic N05; remove the then-N07 node; rewire (the exporter, then N08, was renumbered N07 later); export subset
- `utils.py` normalize_parsed_strings (post-parse)
- `tests/unit_tests/test_roles.py` NEW — role schema selection, glycan adjective normalization, post-parse normalization
