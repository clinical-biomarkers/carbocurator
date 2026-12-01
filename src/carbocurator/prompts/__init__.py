"""Prompt store: every prompt is a text file in prompts/templates/, loaded and rendered here.

File format (see prompts/README.md):

    id: describe
    version: 1
    node: N04 step 2 describe (system, per role)
    variables: [label, entities]
    description: one line
    ---
    <prompt text, with ${variable} placeholders>

Everything after the ``---`` line is the prompt, except the file's final newline. Placeholders use
``string.Template`` syntax (``${name}``); a literal dollar sign is written ``$$``. Rendering fails if a
declared variable is not supplied, if an undeclared one is supplied, or if the text uses a placeholder
that the header does not declare.
"""
from __future__ import annotations

import string
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

from carbocurator.roles import get_role_spec

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


class PromptError(ValueError):
    """A template file is malformed, or rendering was given the wrong variables."""


@dataclass(frozen=True)
class Prompt:
    id: str
    version: int
    node: str
    description: str
    variables: Tuple[str, ...]
    text: str

    def placeholders(self) -> set:
        return set(string.Template(self.text).get_identifiers())

    def render(self, **values: str) -> str:
        missing = [v for v in self.variables if v not in values]
        extra = [v for v in values if v not in self.variables]
        if missing or extra:
            raise PromptError(f"prompt {self.id!r}: missing {missing}, unexpected {extra}")
        return string.Template(self.text).substitute(values)


def _parse(path: Path) -> Prompt:
    raw = path.read_text(encoding="utf-8")
    head, sep, body = raw.partition("\n---\n")
    if not sep:
        raise PromptError(f"{path.name}: no '---' line between header and prompt text")
    meta: Dict[str, str] = {}
    for line in head.splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    for key in ("id", "version", "variables"):
        if key not in meta:
            raise PromptError(f"{path.name}: header lacks '{key}:'")
    if meta["id"] != path.stem:
        raise PromptError(f"{path.name}: id {meta['id']!r} does not match the file name")
    variables = tuple(v.strip() for v in meta["variables"].strip("[]").split(",") if v.strip())
    text = body[:-1] if body.endswith("\n") else body
    prompt = Prompt(meta["id"], int(meta["version"]), meta.get("node", ""), meta.get("description", ""),
                    variables, text)
    undeclared = prompt.placeholders() - set(variables)
    unused = set(variables) - prompt.placeholders()
    if undeclared or unused:
        raise PromptError(f"{path.name}: placeholders not declared {sorted(undeclared)}, "
                          f"declared but unused {sorted(unused)}")
    return prompt


@lru_cache(maxsize=None)
def load(prompt_id: str) -> Prompt:
    path = TEMPLATE_DIR / f"{prompt_id}.prompt"
    if not path.exists():
        raise PromptError(f"no prompt file {path}")
    return _parse(path)


def render(prompt_id: str, **values: str) -> str:
    return load(prompt_id).render(**values)


def all_prompt_ids() -> List[str]:
    return sorted(p.stem for p in TEMPLATE_DIR.glob("*.prompt"))


# ---------------------------------------------------------------------------
# Static system prompts (no variables)
# ---------------------------------------------------------------------------
SCREENING_SYS_PROMPT = render("screening")             # N01
SECTION_FILTER_SYS_PROMPT = render("section_filter")   # N03
SUMMARIZER_SYS_PROMPT = render("summarizer")           # N03
NER_ASSIST_SYS_PROMPT = render("ner")                  # N03 / N03a
ROLE_ID_SYS_PROMPT = render("role_id")                 # N04 step 1
ONTOLOGY_ADJUDICATE_SYS_PROMPT = render("adjudicate")  # N05
VALIDATION_SYS_PROMPT = render("validation")           # N06


# ---------------------------------------------------------------------------
# Role-templated prompts: the role text comes from roles/roles.yaml
# ---------------------------------------------------------------------------
def _spec(role: str) -> dict:
    spec = get_role_spec(role)
    if spec is None:
        raise ValueError(f"Unknown biomarker role: {role!r}")
    return spec


def build_describe_prompt(role: str, entity_terms: List[str]) -> str:
    """System prompt for the verbal-description step of one biomarker role (N04 step 2)."""
    spec = _spec(role)
    return render(
        "describe",
        label=spec["label"],
        label_upper=spec["label"].upper(),
        entities=", ".join(entity_terms) if entity_terms else "(the provided entity list)",
        definition=spec["definition"],
        must_prove=spec["must_prove"],
        questions="\n".join(f"  - {q}" for q in spec["guided_questions"]),
        glycan_purity_rule=render("_glycan_purity_rule"),
        specimen_rule=render("_specimen_rule"),
    )


def build_structure_prompt(role: str) -> str:
    """System prompt for the structure step (N04 step 3); the JSON schema is bound separately."""
    spec = _spec(role)
    return render(
        "structure",
        label=spec["label"],
        required_fields="\n".join(f"    - {k}: {d}" for k, d in spec["required_fields"]),
        optional_fields="\n".join(f"    - {k}: {d}" for k, d in spec["optional_fields"]),
        glycan_purity_rule=render("_glycan_purity_rule"),
        specimen_rule=render("_specimen_rule"),
    )
