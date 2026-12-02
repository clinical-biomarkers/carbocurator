"""Biomarker roles, loaded from roles.yaml (definitions, per-role question sets, annotation fields).

Consumers: prompts (describe/structure text), schemas (role-ID enum, per-role structure schema),
N04 (canonical role names), N06 (required evidence summary), N07 (role_distribution key order).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

ROLES_FILE = Path(__file__).resolve().parent / "roles.yaml"

# Each field entry is (key, human description used in the prompt and schema).
Field = Tuple[str, str]


def _load(path: Path = ROLES_FILE) -> Tuple[List[str], Dict[str, str], Dict[str, Dict[str, Any]]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    order = list(data["order"])
    aliases = {str(k): str(v) for k, v in data["aliases"].items()}
    specs: Dict[str, Dict[str, Any]] = {}
    for role in order:
        r = data["roles"][role]
        specs[role] = {
            "label": r["label"],
            "definition": r["definition"],
            "must_prove": r["must_prove"],
            "guided_questions": list(r["guided_questions"]),
            "required_fields": [(k, d) for k, d in r["required_fields"].items()],
            "optional_fields": [(k, d) for k, d in r["optional_fields"].items()],
        }
    if set(data["roles"]) != set(order):
        raise ValueError(f"{path.name}: 'order' and 'roles' list different roles")
    bad = sorted(set(aliases.values()) - set(order))
    if bad:
        raise ValueError(f"{path.name}: aliases point to unknown roles {bad}")
    return order, aliases, specs


# The 7 routable biological roles. `multicomponent` is an architecture flag, not a route.
ROLE_LIST, ROLE_ALIASES, ROLE_SPECS = _load()


def canonical_role(raw: str) -> str | None:
    """Map a model-emitted role string to a canonical role key, or None if unknown."""
    if not raw:
        return None
    return ROLE_ALIASES.get(str(raw).strip().lower())


def get_role_spec(role: str) -> Dict[str, Any] | None:
    key = canonical_role(role)
    return ROLE_SPECS.get(key) if key else None


def role_required_keys(role: str) -> List[str]:
    spec = get_role_spec(role)
    return [k for k, _ in spec["required_fields"]] if spec else []
