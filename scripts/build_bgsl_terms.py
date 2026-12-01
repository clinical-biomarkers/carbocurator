#!/usr/bin/env python3
"""build_bgsl_terms.py — turn a bGSL text-mining release TSV into the flat term file
that `src/carbocurator/ontology.py` loads and embeds into the bGSL vector store.

bGSL (Biomarker Glycan Structure Lexicon) supersedes the retired GSD naming; the
glycan resource, its term file and its Chroma store all use `bgsl` now.

Input  : data/workspace/bGSL_text_mining_terms_<tag>.tsv   (9 columns)
             term, bgsl_id, exact_synonyms, abbreviations, broad_synonyms,
             narrow_synonyms, related_synonyms, description, hidden
Output : data/workspace/bgsl_terms.txt                     (one term per line)

Line format — every field carries its TSV header name, so each embedded document is
self-describing when it is handed back to the adjudicator model:

    term: Lewis X | bgsl_id: bGSL:<uuid> | exact_synonyms: Le(x); CD15 | \
    abbreviations: LeX | broad_synonyms: ... | narrow_synonyms: ... | \
    related_synonyms: ... | description: ...

`term` and `bgsl_id` are always present; a field with no value is left out rather than
written as an empty placeholder, which keeps the retrieved candidates short for the
small reasoning model. Values are pipe-free and single-line, so ' | ' stays an
unambiguous field separator.

`hidden`: the release marks hyper-specific terms that would crowd real author wording
out of a top-k retrieval. Per the release notes those rows are dropped WITH their
synonyms and abbreviations — dropping only the label would let the same hyper-specific
surface forms back in through the alias fields. `hidden` is therefore a build-time
filter and is not written to the output.

Usage
-----
    python scripts/build_bgsl_terms.py                     # newest TSV in data/workspace
    python scripts/build_bgsl_terms.py --tsv <path> --out <path>
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Dict, List

WORKSPACE = Path(__file__).parents[1] / "data" / "workspace"

# Written in this order; `term` and `bgsl_id` are mandatory, the rest are optional.
FIELD_ORDER: List[str] = [
    "term",
    "bgsl_id",
    "exact_synonyms",
    "abbreviations",
    "broad_synonyms",
    "narrow_synonyms",
    "related_synonyms",
    "description",
]
REQUIRED_COLUMNS = set(FIELD_ORDER) | {"hidden"}

_WS = re.compile(r"\s+")


def clean(value: str | None) -> str:
    """Single-line, pipe-free, whitespace-collapsed field value."""
    text = _WS.sub(" ", (value or "").replace("|", "/")).strip()
    return "" if text.lower() in ("", "none", "null", "n/a") else text


def latest_tsv() -> Path:
    hits = sorted(WORKSPACE.glob("bGSL_text_mining_terms_*.tsv"))
    if not hits:
        raise SystemExit(
            f"No bGSL_text_mining_terms_*.tsv found in {WORKSPACE}. "
            "Copy the release TSV there or pass --tsv."
        )
    return hits[-1]


def build(tsv_path: Path, out_path: Path) -> Dict[str, int]:
    with open(tsv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"{tsv_path.name} is missing columns: {sorted(missing)}")
        rows = list(reader)

    stats = {"rows": len(rows), "hidden": 0, "skipped": 0, "written": 0, "with_exact_synonyms": 0}
    seen_ids: set[str] = set()
    lines: List[str] = []

    for row in rows:
        if (row.get("hidden") or "").strip().upper() == "TRUE":
            stats["hidden"] += 1
            continue

        term = clean(row.get("term"))
        bgsl_id = clean(row.get("bgsl_id"))
        if not term or not bgsl_id:
            stats["skipped"] += 1
            print(f"[WARN] row without term or bgsl_id skipped: {row!r}", file=sys.stderr)
            continue
        if bgsl_id in seen_ids:
            stats["skipped"] += 1
            print(f"[WARN] duplicate bgsl_id skipped: {bgsl_id} ({term})", file=sys.stderr)
            continue
        seen_ids.add(bgsl_id)

        parts = [f"term: {term}", f"bgsl_id: {bgsl_id}"]
        for field in FIELD_ORDER[2:]:
            value = clean(row.get(field))
            if value:
                parts.append(f"{field}: {value}")
                if field == "exact_synonyms":
                    stats["with_exact_synonyms"] += 1
        lines.append(" | ".join(parts))
        stats["written"] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsv", type=Path, default=None, help="bGSL text-mining release TSV")
    ap.add_argument("--out", type=Path, default=WORKSPACE / "bgsl_terms.txt", help="output term file")
    args = ap.parse_args()

    tsv_path = args.tsv or latest_tsv()
    stats = build(tsv_path, args.out)

    print(f"source            : {tsv_path}")
    print(f"output            : {args.out}")
    print(f"rows in TSV       : {stats['rows']}")
    print(f"hidden (excluded) : {stats['hidden']}")
    print(f"malformed skipped : {stats['skipped']}")
    print(f"terms written     : {stats['written']}")
    print(f"  with exact_synonyms: {stats['with_exact_synonyms']}")
    print("\nNOTE: the bGSL vector store must be rebuilt after this file changes; "
          "ontology.py detects the change via the term-file hash and reindexes automatically.")


if __name__ == "__main__":
    main()
