"""Collect prompts, role specs and grammar schemas from whatever the code currently is."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SAMPLE_ENTITIES = ["sialyl Lewis x", "core fucose"]


def collect() -> dict:
    src = REPO / "src" / "agent"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import prompts
    import roles
    import schemas

    static = {name: getattr(prompts, name) for name in (
        "SCREENING_SYS_PROMPT", "NER_ASSIST_SYS_PROMPT", "SECTION_FILTER_SYS_PROMPT", "SUMMARIZER_SYS_PROMPT",
        "ROLE_ID_SYS_PROMPT", "ONTOLOGY_ADJUDICATE_SYS_PROMPT", "VALIDATION_SYS_PROMPT")}
    for role in roles.ROLE_LIST:
        static[f"describe:{role}"] = prompts.build_describe_prompt(role, SAMPLE_ENTITIES)
        static[f"describe_empty:{role}"] = prompts.build_describe_prompt(role, [])
        static[f"structure:{role}"] = prompts.build_structure_prompt(role)
    grammar = {
        "input": schemas.INPUT_SCHEMA,
        "ner": schemas.build_ner_schema(), "screening": schemas.build_screening_schema(),
        "validation": schemas.build_validation_schema(), "section_filter": schemas.build_section_filter_schema(),
        "adjudication": schemas.build_adjudication_schema(), "role_id": schemas.build_role_id_schema(),
    }
    for role in roles.ROLE_LIST:
        grammar[f"structure:{role}"] = schemas.build_structure_schema(role)
    role_data = {"ROLE_LIST": roles.ROLE_LIST, "ROLE_ALIASES": roles.ROLE_ALIASES,
                 "ROLE_SPECS": roles.ROLE_SPECS}
    return {"prompts": static, "schemas": grammar, "roles": role_data}
