#!/usr/bin/env python3
"""build_go_complex_terms.py — build the protein-complex lexicon from Gene Ontology.

Replaces the EBI Complex Portal lookup, which was a blind "take the first search hit" API call
and produced a 100% wrong-answer rate in production ("free prostate-specific antigen" ->
a cohesin complex, "saliva proteins" -> the 26S proteasome).

Scope: the `cellular_component` namespace only, seeded from the complex roots below and expanded
down `is_a` / `part_of` to the leaves. Everything else in GO (molecular function, biological
process, and non-complex cellular components) is excluded — a glycan carrier is a complex or it
is a single-gene protein that belongs in UniProt.

Input  : a go-basic.obo release (downloaded, or passed with --obo)
Output : data/workspace/go_complex_terms.txt

Line format matches the other term files — each field labelled by name so the retrieved document
is self-describing to the adjudicator model:

    term: <name> | go_id: GO:0000000 | exact_synonyms: ... | broad_synonyms: ... | description: ...

Usage
-----
    python scripts/build_go_complex_terms.py --obo go-basic.obo
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Set

WORKSPACE = Path(__file__).parents[1] / "data" / "workspace"
OBO_URL = "http://purl.obolibrary.org/obo/go/go-basic.obo"

# Seed terms, given by name so the file documents intent rather than opaque ids. Most are already
# descendants of "protein-containing complex"; they are listed explicitly so that a GO restructure
# cannot silently drop one.
SEED_NAMES = [
    "protein-containing complex",
    "SmD-containing SMN-Sm protein complex",
    "Lsm-containing SMN-Sm protein complex",
    "SMN-Sm protein complex",
    "HDL-containing protein-lipid-RNA complex",
    "LDL-containing protein-lipid-RNA complex",
    "survivin complex",
    "mitochondrial protein-containing complex",
    "nuclear protein-containing complex",
    "endoplasmic reticulum protein-containing complex",
    "intracellular protein-containing complex",
    "extracellular protein-containing complex",
]
# Alternative labels GO uses for a few of the seeds above.
SEED_ALIASES = {
    "SMN-Sm protein complex": ["SMN-containing protein complex"],
    "survivin complex": ["Baculoviral IAP repeat-containing protein 5 complex"],
}

_WS = re.compile(r"\s+")


def clean(value: str) -> str:
    return _WS.sub(" ", (value or "").replace("|", "/")).strip()


def parse_obo(path: Path) -> List[Dict]:
    """Minimal OBO [Term] reader — id, name, namespace, synonyms, def, is_a/part_of, obsolete."""
    terms, cur = [], None
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line == "[Term]":
                cur = defaultdict(list)
                terms.append(cur)
                continue
            if line.startswith("[") and line.endswith("]"):
                cur = None          # [Typedef] and friends
                continue
            if cur is None or not line or ": " not in line:
                continue
            key, _, val = line.partition(": ")
            if key in ("id", "name", "namespace", "def", "is_obsolete"):
                cur[key] = [val]
            elif key == "synonym":
                cur["synonym"].append(val)
            elif key == "is_a":
                cur["parent"].append(val.split("!")[0].strip())
            elif key == "relationship" and val.startswith("part_of "):
                cur["parent"].append(val.split()[1].strip())
    return [t for t in terms if t.get("id")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obo", type=Path, default=None, help="go-basic.obo (downloaded if omitted)")
    ap.add_argument("--out", type=Path, default=WORKSPACE / "go_complex_terms.txt")
    args = ap.parse_args()

    obo = args.obo
    if obo is None or not obo.exists():
        obo = WORKSPACE / "go-basic.obo"
        if not obo.exists():
            print(f"downloading {OBO_URL} ...", file=sys.stderr)
            urllib.request.urlretrieve(OBO_URL, obo)

    terms = parse_obo(obo)
    by_id = {t["id"][0]: t for t in terms}
    cc = {tid: t for tid, t in by_id.items()
          if t.get("namespace", [""])[0] == "cellular_component" and not t.get("is_obsolete")}

    # name -> id, over the cellular_component slice (names are unique within a namespace)
    by_name = {t["name"][0].lower(): tid for tid, t in cc.items() if t.get("name")}

    seeds: Set[str] = set()
    for name in SEED_NAMES:
        candidates = [name] + SEED_ALIASES.get(name, [])
        tid = next((by_name[c.lower()] for c in candidates if c.lower() in by_name), None)
        if tid:
            seeds.add(tid)
        else:
            print(f"[WARN] seed not found in cellular_component: {name!r}", file=sys.stderr)

    # children index, restricted to the cellular_component slice
    children: Dict[str, List[str]] = defaultdict(list)
    for tid, t in cc.items():
        for parent in t.get("parent", []):
            if parent in cc:
                children[parent].append(tid)

    keep: Set[str] = set()
    queue = deque(seeds)
    while queue:
        tid = queue.popleft()
        if tid in keep:
            continue
        keep.add(tid)
        queue.extend(children.get(tid, []))

    lines: List[str] = []
    n_syn = 0
    for tid in sorted(keep, key=lambda x: cc[x]["name"][0].lower()):
        t = cc[tid]
        name = clean(t["name"][0])
        exact, broad = [], []
        for syn in t.get("synonym", []):
            m = re.match(r'"(.*?)"\s+(EXACT|NARROW|BROAD|RELATED)', syn)
            if not m:
                continue
            text, scope = clean(m.group(1)), m.group(2)
            if scope == "EXACT":
                exact.append(text)
            elif scope in ("BROAD", "NARROW", "RELATED"):
                broad.append(text)
        definition = ""
        if t.get("def"):
            m = re.match(r'"(.*?)"', t["def"][0])
            definition = clean(m.group(1)) if m else ""

        parts = [f"term: {name}", f"go_id: {tid}"]
        if exact:
            parts.append("exact_synonyms: " + "; ".join(dict.fromkeys(exact)))
            n_syn += 1
        if broad:
            parts.append("related_synonyms: " + "; ".join(dict.fromkeys(broad)))
        if definition:
            parts.append(f"description: {definition}")
        lines.append(" | ".join(parts))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"source            : {obo}")
    print(f"output            : {args.out}")
    print(f"GO terms in file  : {len(terms)}")
    print(f"cellular_component: {len(cc)}")
    print(f"seed roots found  : {len(seeds)} / {len(SEED_NAMES)}")
    print(f"complex terms kept: {len(keep)}   (with exact synonyms: {n_syn})")


if __name__ == "__main__":
    main()
