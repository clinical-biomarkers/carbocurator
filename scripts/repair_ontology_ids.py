#!/usr/bin/env python3
"""repair_ontology_ids.py — re-derive every ontology id/name in an exported run from the source files.

Why this exists: the N05 adjudicator returns the entry text it was shown, re-emitted by the model,
and re-emission is lossy. A completed run contained a bGSL UUID with an entire group dropped (an
id that exists nowhere), pairs whose name and id named two different terms, and entries whose
reformatting defeated name-splitting so the "name" was the whole line.

`ontology.canonicalize()` now blocks all of that at source, but a run finished before the fix can
be repaired offline: mapping an id to its record is a pure lookup, with no model involved, so the
result is identical to what a re-run would produce without spending another two days on one.

Ids that cannot be found in the source file are cleared rather than kept — a fabricated identifier
in a published dataset is worse than a blank.

Usage:  python scripts/repair_ontology_ids.py <run_name> [--apply]
        (dry-run by default; --apply rewrites the batch files after taking a .backup copy)
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
CURATION = ROOT / "data" / "processed" / "curation"
sys.path.insert(0, str(ROOT / "src" / "agent"))

import ontology as onto  # noqa: E402

# (entity type, id field, name field) — specimen is nested and handled separately
FIELDS = [
    ("glycan", "glycan_id", "glycan_mapped_name"),
    ("disease", "disease_id", "disease_mapped_name"),
]


def repair_relation(rel: dict, stats: collections.Counter, examples: list) -> bool:
    changed = False

    def apply(label, etype, cur_id, cur_name, setter):
        nonlocal changed
        if not cur_id:
            return
        canon = onto.canonicalize(etype, cur_id, cur_name)
        new_id, new_name = canon.get("mapped_id"), canon.get("mapped_name")
        if new_id == cur_id and new_name == cur_name:
            return
        kind = ("cleared" if not new_id else
                "id corrected" if new_id != cur_id else "name corrected")
        stats[f"{label}: {kind}"] += 1
        if len(examples) < 25:
            examples.append(f"  {label:8s} {kind:14s} {cur_id} {cur_name!r} -> {new_id} {new_name!r}")
        setter(new_id, new_name)
        changed = True

    for etype, id_f, name_f in FIELDS:
        def setter(i, n, _id_f=id_f, _name_f=name_f):
            rel[_id_f], rel[_name_f] = i, n
        apply(etype, etype, rel.get(id_f), rel.get(name_f), setter)

    sp = rel.get("specimen") or {}
    if str(sp.get("mapped_id") or "").startswith(("UBERON", "CL")):
        def sp_setter(i, n):
            sp["mapped_id"], sp["mapped_name"] = i, n
            if not i:
                sp["ontology"] = None
        apply("specimen", "specimen", sp.get("mapped_id"), sp.get("mapped_name"), sp_setter)

    if str(rel.get("protein_id") or "").startswith("GO:"):
        def pr_setter(i, n):
            rel["protein_id"], rel["protein_mapped_name"] = i, n
            if not i:
                rel["protein_ontology"] = None
        apply("protein", "protein", rel.get("protein_id"), rel.get("protein_mapped_name"), pr_setter)

    return changed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--apply", action="store_true", help="rewrite the files (default: dry run)")
    args = ap.parse_args()

    run_dir = Path(args.run) if Path(args.run).exists() else CURATION / args.run
    if not run_dir.exists():
        raise SystemExit(f"run not found: {args.run}")

    stats: collections.Counter = collections.Counter()
    examples: list = []
    total_rel = total_changed = 0
    files = sorted(run_dir.glob("curations_batch_*.jsonl"))

    for path in files:
        out_lines, file_changed = [], False
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                for rel in rec.get("relations", []):
                    total_rel += 1
                    if repair_relation(rel, stats, examples):
                        total_changed += 1
                        file_changed = True
                out_lines.append(json.dumps(rec, ensure_ascii=False))
        if args.apply and file_changed:
            shutil.copy2(path, path.with_suffix(".jsonl.backup"))
            path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    print(f"run       : {run_dir}")
    print(f"files     : {len(files)}")
    print(f"relations : {total_rel}")
    print(f"repaired  : {total_changed}  ({total_changed / max(total_rel, 1):.2%})")
    print(f"mode      : {'APPLIED (originals kept as .jsonl.backup)' if args.apply else 'dry run'}")
    if stats:
        print("\nby kind:")
        for k, v in stats.most_common():
            print(f"  {v:5d}  {k}")
        print("\nexamples:")
        for e in examples:
            print(e)
    else:
        print("\nnothing to repair — every id already matches its source record")


if __name__ == "__main__":
    main()
