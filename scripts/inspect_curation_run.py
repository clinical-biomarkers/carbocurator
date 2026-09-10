#!/usr/bin/env python3
"""inspect_curation_run.py — sanity report for one curation run directory.

Reads the batch artifacts a run writes under data/processed/curation/<run>/ and prints:
  - pipeline funnel (screened -> full text -> NER -> relations -> mapped -> final)
  - error/violation tallies pulled from errors_*.jsonl and violations_*.jsonl
  - ontology id coverage per entity type (the "with id" checks: condition, specimen, glycan)
  - role distribution and per-role annotation fill rates
  - field fill rates on the exported relations

Usage:  python scripts/inspect_curation_run.py <run_name_or_path> [--relations N]
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
CURATION_DIR = ROOT / "data" / "processed" / "curation"
AGENT_DIR = ROOT / "src" / "agent"
sys.path.insert(0, str(AGENT_DIR))

from roles import ROLE_SPECS, ROLE_LIST  # noqa: E402

# Specimen words used only to estimate how many missing specimens were recoverable from the
# evidence text. Diagnostic aid for this report — the pipeline itself does not use this list.
_SPECIMEN_HINT = re.compile(
    r"\b(serum|sera|plasma|whole blood|peripheral blood|blood|urine|saliva|"
    r"cerebrospinal fluid|CSF|tissue|biopsy|biopsies|cell line|synovial fluid|stool|"
    r"faeces|feces|milk|sputum|bile|ascites|amniotic fluid|semen|lymph node)\b",
    re.IGNORECASE,
)


def read_jsonl(path: Path):
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def collect(run_dir: Path, stem: str):
    rows = []
    for path in sorted(run_dir.glob(f"{stem}_batch_*.jsonl")):
        rows.extend(read_jsonl(path))
    return rows


def pct(n, d):
    return f"{n / d:6.1%}" if d else "     -"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run name under data/processed/curation/, or a path")
    ap.add_argument("--relations", type=int, default=0, help="dump N relations verbatim")
    args = ap.parse_args()

    run_dir = Path(args.run)
    if not run_dir.exists():
        run_dir = CURATION_DIR / args.run
    if not run_dir.exists():
        raise SystemExit(f"run directory not found: {args.run}")

    curations = collect(run_dir, "curations")
    runlogs = collect(run_dir, "runlog")
    errors = collect(run_dir, "errors")
    violations = collect(run_dir, "violations")
    curated = read_jsonl(run_dir / "curated_list.jsonl")

    print("=" * 78)
    print(f"RUN  {run_dir}")
    print("=" * 78)

    # ---------------------------------------------------------------- funnel
    status = collections.Counter(r.get("status") for r in curated)
    screened = collections.Counter(
        (c.get("screening") or {}).get("decision", "?") for c in curations
    )
    modes = collections.Counter((c.get("flags") or {}).get("text_mode", "?") for c in curations)
    counts = collections.Counter()
    for r in runlogs:
        for k, v in (r.get("counts") or {}).items():
            counts[k] += v

    print("\n-- PIPELINE FUNNEL --")
    print(f"  curated_list statuses      : {dict(status)}")
    print(f"  articles exported          : {len(curations)}")
    print(f"  screening decisions        : {dict(screened)}")
    print(f"  text_mode                  : {dict(modes)}")
    for k in ("entities", "relations_extracted", "relations_mapped",
              "relations_validated", "relations_final", "violations"):
        print(f"  {k:27s}: {counts[k]}")

    # ------------------------------------------------------------- full text
    pmc_wanted = [c for c in curations if (c.get("flags") or {}).get("needs_fulltext")]
    pmc_have = [c for c in pmc_wanted if (c.get("flags") or {}).get("has_pmcid")]
    pmc_ok = [c for c in pmc_have if (c.get("flags") or {}).get("can_use_fulltext")]
    print("\n-- FULL-TEXT RETRIEVAL (N02) --")
    print(f"  needs_fulltext             : {len(pmc_wanted)}")
    print(f"    of those, has PMCID      : {len(pmc_have)}")
    print(f"    of those, retrieved OK   : {len(pmc_ok)}  {pct(len(pmc_ok), len(pmc_have))}")

    # ---------------------------------------------------------------- errors
    print("\n-- ERRORS / VIOLATIONS --")
    err_kinds = collections.Counter()
    for rec in errors:
        for m in rec.get("error_messages", []):
            content = (m.get("content") or "").strip()
            head = re.sub(r"^Node_\S+\.\s*", "", content)
            head = re.sub(r"\s+", " ", head)[:90]
            err_kinds[head] += 1
    print(f"  articles with error messages: {len(errors)}")
    for msg, n in err_kinds.most_common(15):
        print(f"    {n:4d}  {msg}")
    vio_kinds = collections.Counter()
    for rec in violations:
        for v in rec.get("violations", []):
            vio_kinds[v.get("code", "?")] += 1
    print(f"  violation codes             : {dict(vio_kinds)}")

    # ------------------------------------------------------- ontology tiers
    tiers = collections.defaultdict(collections.Counter)
    for r in runlogs:
        for etype, d in (r.get("ontology_match_types") or {}).items():
            for tier, n in d.items():
                tiers[etype][tier] += n
    if tiers:
        print("\n-- ONTOLOGY LOOKUP TIER (which tier answered each resolve) --")
        for etype in sorted(tiers):
            print(f"  {etype:10s}: {dict(tiers[etype])}")

    # --------------------------------------------------------- relation view
    rels = [rel for c in curations for rel in c.get("relations", [])]
    n = len(rels)
    print(f"\n-- RELATIONS ({n}) --")
    if not n:
        print("  (none)")
        return

    def filled(key):
        return sum(1 for r in rels if r.get(key) not in (None, "", [], {}, False))

    print("\n  ontology id coverage:")
    gly = filled("glycan_id")
    dis = filled("disease_id")
    spo = sum(1 for r in rels if (r.get("specimen") or {}).get("original"))
    spi = sum(1 for r in rels if (r.get("specimen") or {}).get("mapped_id"))
    spec_recoverable = 0
    for r in rels:
        if (r.get("specimen") or {}).get("original"):
            continue
        text = " ".join((e.get("sentence") or "") for e in r.get("evidence_sentences", []))
        if _SPECIMEN_HINT.search(text):
            spec_recoverable += 1
    print(f"    glycan_id  (bGSL)        {gly:5d} / {n}  {pct(gly, n)}")
    print(f"    disease_id (DOID)        {dis:5d} / {n}  {pct(dis, n)}   <- condition with id")
    print(f"    specimen text present    {spo:5d} / {n}  {pct(spo, n)}")
    print(f"    specimen_id (UBERON/CL)  {spi:5d} / {n}  {pct(spi, n)}   <- specimen with id")
    print(f"    specimen missing but a specimen word is in the evidence: {spec_recoverable}")
    spa = sum(1 for r in rels if (r.get("specimen") or {}).get("annotation"))
    print(f"    specimen_annotation set  {spa:5d} / {n}  {pct(spa, n)}")
    src = collections.Counter((r.get("specimen") or {}).get("source") for r in rels)
    print(f"    specimen provenance      {dict(src)}")
    panels = sum(1 for r in runlogs if r.get("single_survivor_panel"))
    print(f"    articles where a panel lost every component but one: {panels}")
    print(f"    species_id               {filled('species_id'):5d} / {n}  {pct(filled('species_id'), n)}")
    print(f"    protein_id               {filled('protein_id'):5d} / {n}  {pct(filled('protein_id'), n)}")

    print("\n  other field fill rates:")
    for k in ("glycan_metadata", "species_name", "protein_name", "sample_preparation",
              "direction", "metrics", "measurement_method", "is_multicomponent",
              "negated_or_hedged", "evidence_sentences"):
        v = filled(k)
        print(f"    {k:24s} {v:5d} / {n}  {pct(v, n)}")

    roles = collections.Counter()
    for r in rels:
        for role in r.get("biomarker_role") or []:
            roles[role] += 1
    print("\n  role distribution:")
    for role in ROLE_LIST:
        print(f"    {role:16s} {roles[role]:5d}")
    unknown = set(roles) - set(ROLE_LIST)
    if unknown:
        print(f"    !! roles outside ROLE_LIST: {sorted(unknown)}")

    # ---------------------------------------- role annotation consistency
    print("\n  role annotation fill rates (required marked *; keys not in ROLE_SPECS marked !!):")
    per_role = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    role_rows = collections.Counter()
    orphan_roles = collections.Counter()
    for r in rels:
        for role, ann in (r.get("role_annotations") or {}).items():
            if role not in ROLE_SPECS:
                orphan_roles[role] += 1
                continue
            if role not in (r.get("biomarker_role") or []):
                orphan_roles[f"{role} (not in biomarker_role)"] += 1
            role_rows[role] += 1
            if not isinstance(ann, dict):
                orphan_roles[f"{role} (non-dict annotations)"] += 1
                continue
            for k, v in ann.items():
                per_role[role][k][0 if v not in (None, "", [], {}) else 1] += 1
    for role in sorted(per_role):
        spec = ROLE_SPECS[role]
        req = {k for k, _ in spec["required_fields"]}
        opt = {k for k, _ in spec["optional_fields"]}
        print(f"    [{role}]  rows={role_rows[role]}")
        for k in sorted(per_role[role]):
            f, z = per_role[role][k]
            mark = "*" if k in req else (" " if k in opt else "!!")
            print(f"      {mark} {k:38s} filled={f:4d} null={z:4d}")
        for k in sorted(req - set(per_role[role])):
            print(f"      * {k:38s} NEVER EMITTED")
    if orphan_roles:
        print(f"    !! annotation key problems: {dict(orphan_roles)}")

    if args.relations:
        print("\n-- SAMPLE RELATIONS --")
        for r in rels[: args.relations]:
            print(json.dumps(r, ensure_ascii=False, indent=1))
            print("-" * 60)


if __name__ == "__main__":
    main()
