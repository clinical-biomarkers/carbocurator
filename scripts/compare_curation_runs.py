#!/usr/bin/env python3
"""compare_curation_runs.py — side-by-side A/B of two curation runs over the same input.

Prints the metrics that decide whether a change helped: pipeline funnel, ontology id coverage
(condition-with-id and specimen-with-id first), field fill rates, and required role-annotation
fill. Use it before promoting a change to a full run.

Usage:  python scripts/compare_curation_runs.py <run_a> <run_b>
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
CURATION_DIR = ROOT / "data" / "processed" / "curation"
sys.path.insert(0, str(ROOT / "src"))  # or: pip install -e .

from carbocurator.roles import ROLE_SPECS  # noqa: E402
from _runfiles import batch_files  # noqa: E402


def load(run: str):
    d = Path(run)
    if not d.exists():
        d = CURATION_DIR / run
    if not d.exists():
        raise SystemExit(f"run not found: {run}")
    curations, runlogs, errors = [], [], []
    for stem, sink in (("curations", curations), ("runlog", runlogs), ("errors", errors)):
        for path in batch_files(d, stem):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        sink.append(json.loads(line))
    return d, curations, runlogs, errors


def metrics(curations, runlogs, errors):
    rels = [r for c in curations for r in c.get("relations", [])]
    n = len(rels)
    counts = collections.Counter()
    for r in runlogs:
        for k, v in (r.get("counts") or {}).items():
            counts[k] += v
    m = {
        "articles": len(curations),
        "RELEVANT": sum(1 for c in curations if (c.get("screening") or {}).get("decision") == "RELEVANT"),
        "fulltext mode": sum(1 for c in curations if (c.get("flags") or {}).get("text_mode") in ("fulltext", "chunked")),
        "entities": counts["entities"],
        "relations extracted": counts["relations_extracted"],
        "relations final": n,
        "error messages": sum(len(e.get("error_messages", [])) for e in errors),
    }
    if n:
        m["glycan_id %"] = 100 * sum(1 for r in rels if r.get("glycan_id")) / n
        m["condition_id %"] = 100 * sum(1 for r in rels if r.get("disease_id")) / n
        m["specimen text %"] = 100 * sum(1 for r in rels if (r.get("specimen") or {}).get("original")) / n
        m["specimen_id %"] = 100 * sum(1 for r in rels if (r.get("specimen") or {}).get("mapped_id")) / n
        for k in ("species_name", "protein_name", "metrics", "measurement_method",
                  "sample_preparation"):
            m[f"{k} %"] = 100 * sum(1 for r in rels if r.get(k) not in (None, "", [], {}, False)) / n
        req_f = req_t = 0
        for r in rels:
            for role, ann in (r.get("role_annotations") or {}).items():
                spec = ROLE_SPECS.get(role)
                if not spec or not isinstance(ann, dict):
                    continue
                for key, _ in spec["required_fields"]:
                    req_t += 1
                    if ann.get(key) not in (None, "", [], {}):
                        req_f += 1
        m["required role annots %"] = 100 * req_f / req_t if req_t else 0.0
    return m, rels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    args = ap.parse_args()

    da, ca, la, ea = load(args.run_a)
    db, cb, lb, eb = load(args.run_b)
    ma, rels_a = metrics(ca, la, ea)
    mb, rels_b = metrics(cb, lb, eb)

    print(f"A = {da.name}")
    print(f"B = {db.name}\n")
    print(f"{'metric':26s} {'A':>10s} {'B':>10s} {'delta':>10s}")
    print("-" * 60)
    for k in ma:
        a, b = ma[k], mb.get(k, 0)
        fmt = "{:10.1f}" if k.endswith("%") else "{:10.0f}"
        delta = b - a
        mark = "" if abs(delta) < 1e-9 else ("  +" if delta > 0 else "  -")
        print(f"{k:26s} {fmt.format(a)} {fmt.format(b)} {fmt.format(delta)}{mark}")

    # which specimens the backfill recovered (B only)
    src = collections.Counter((r.get("specimen") or {}).get("source") for r in rels_b)
    print(f"\nB specimen provenance: {dict(src)}")


if __name__ == "__main__":
    main()
