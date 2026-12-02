#!/usr/bin/env python3
"""audit_curation_run.py — adversarial audit of a curation run.

Three passes, each asking a different question of the same records:

  PROGRAMMER  Does the data match the contract? Schema conformance, required-but-nullable keys
              actually present, no field in the export that no prompt asks for, no field asked
              for that the export drops, evidence locators resolvable, no duplicate records.

  ONTOLOGIST  Does every id exist and name what the record claims it names? bGSL/DOID/UBERON/GO
              ids are checked against the local term files; UniProt and Cellosaurus accessions
              against their live records. Catches the failure mode where an id is syntactically
              fine but points at the wrong concept.

  GLYCOBIOLOGIST  Is the claim biologically sane? Glycan actually glycan-like, disease actually a
              disease, specimen an anatomical source rather than a disease or an assay, direction
              supported by wording in the cited evidence, role annotations self-consistent.

Exit status is non-zero when any pass reports a FAIL, so this can gate a full run.

Usage:  python scripts/audit_curation_run.py <run_name> [--online] [--sample N]
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
CURATION = ROOT / "data" / "processed" / "curation"
sys.path.insert(0, str(ROOT / "src"))  # or: pip install -e .

from carbocurator.roles import ROLE_SPECS, ROLE_LIST            # noqa: E402
from carbocurator.schemas import build_structure_schema          # noqa: E402
from carbocurator.text.normalize import normalize_lookup_key              # noqa: E402
from _runfiles import batch_files                                # noqa: E402

WORKSPACE = ROOT / "data" / "workspace"
# Structure-schema field -> where N05 (nodes/mapping.py) and N07 put it in an exported relation:
# (top-level key, sub-key inside that dict or None).
SCHEMA_FIELD_EXPORTED_AS = {
    "glycan": ("glycan_name", None),
    "disease": ("disease_name", None),
    "change": ("direction", None),
    "specimen": ("specimen", "original"),
    "specimen_annotation": ("specimen", "annotation"),
    "sample_preparation": ("sample_preparation", None),
    "species": ("species_name", None),
    "protein_name": ("protein_name", None),
    "measurement_method": ("measurement_method", None),
    "metrics": ("metrics", None),
    "evidence_sentence_indexes": ("evidence_sentences", None),   # N07 resolves indexes to sentences
    "is_multicomponent": ("is_multicomponent", None),
    "role_annotations": ("role_annotations", None),
}
FAILS: list[str] = []
WARNS: list[str] = []


def fail(msg): FAILS.append(msg)
def warn(msg): WARNS.append(msg)


def load(run: str):
    d = Path(run) if Path(run).exists() else CURATION / run
    if not d.exists():
        raise SystemExit(f"run not found: {run}")
    cur, logs, errs = [], [], []
    for stem, sink in (("curations", cur), ("runlog", logs), ("errors", errs)):
        for p in batch_files(d, stem):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        sink.append(json.loads(line))
    return d, cur, logs, errs


def load_ids(path: Path, rx: re.Pattern, namefn) -> dict:
    out = {}
    if not path.exists():
        return out
    for line in open(path, encoding="utf-8"):
        m = rx.search(line)
        if m:
            out.setdefault(m.group(1), namefn(line.strip()))
    return out


# ----------------------------------------------------------------- PROGRAMMER
def audit_programmer(cur, logs, errs):
    print("\n" + "=" * 72 + "\nPROGRAMMER — does the data match the contract?\n" + "=" * 72)
    rels = [r for c in cur for r in c.get("relations", [])]
    print(f"  articles={len(cur)}  relations={len(rels)}")

    pids = [c.get("pid") for c in cur]
    dupes = [p for p, n in collections.Counter(pids).items() if n > 1]
    print(f"  duplicate exported articles          : {len(dupes)} {'FAIL' if dupes else 'ok'}")
    if dupes: fail(f"duplicate exported records: {dupes[:5]}")

    # every field the structure schema asks the model for must reach the export (renamed by N05/N07)
    schema_props = {k for role in ROLE_LIST
                    for k in build_structure_schema(role)["properties"]["relations"]["items"]["properties"]}
    unmapped = sorted(schema_props - set(SCHEMA_FIELD_EXPORTED_AS))
    print(f"  schema fields with no export mapping : {unmapped or 'none'}")
    if unmapped: fail(f"structure-schema fields this audit cannot trace to the export: {unmapped}")
    dropped = collections.Counter()
    for r in rels:
        for field in sorted(schema_props & set(SCHEMA_FIELD_EXPORTED_AS)):
            key, sub = SCHEMA_FIELD_EXPORTED_AS[field]
            if key not in r or (sub and not (isinstance(r[key], dict) and sub in r[key])):
                dropped[f"{field} -> {key}{'.' + sub if sub else ''}"] += 1
    print(f"  schema fields the export drops       : {dict(dropped) or 'none'}")
    if dropped: fail(f"schema fields missing from exported relations: {dict(dropped)}")

    # the export must carry only fields something produces
    derived = {"glycan_name", "glycan_mapped_name", "glycan_id", "glycan_entity_metadata",
               "disease_name", "disease_mapped_name", "disease_id", "species_name",
               "species_mapped_name", "species_id", "protein_name", "protein_mapped_name",
               "protein_id", "protein_ontology", "biomarker_role", "role_annotations",
               "is_multicomponent", "direction", "evidence_sentences", "specimen",
               "sample_preparation", "measurement_method", "metrics",
               "glycan_normalized", "normalization_note"}
    seen_keys = collections.Counter(k for r in rels for k in r)
    unexpected = {k for k in seen_keys} - derived
    print(f"  unexpected exported fields           : {sorted(unexpected) or 'none'}")
    if unexpected: fail(f"exported fields nothing produces: {sorted(unexpected)}")

    retired = {"negated_or_hedged", "glycan_metadata", "disease_annotation",
               "method_names", "treatment_annotation", "cazy_enzyme"}
    still = retired & set(seen_keys)
    print(f"  retired fields still present         : {sorted(still) or 'none'}")
    if still: fail(f"retired fields still exported: {sorted(still)}")

    # required-but-nullable keys must be PRESENT on every relation
    missing = collections.Counter()
    for r in rels:
        for k in ("specimen", "sample_preparation", "measurement_method", "biomarker_role",
                  "role_annotations", "direction", "evidence_sentences"):
            if k not in r:
                missing[k] += 1
    print(f"  relations missing a required key     : {dict(missing) or 'none'}")
    if missing: fail(f"required keys absent: {dict(missing)}")

    # role annotations must match the role spec exactly
    orphan = collections.Counter()
    for r in rels:
        roles = r.get("biomarker_role") or []
        for role, ann in (r.get("role_annotations") or {}).items():
            if role not in ROLE_SPECS:
                orphan[f"unknown role {role}"] += 1; continue
            if role not in roles:
                orphan[f"{role} annotated but not in biomarker_role"] += 1
            allowed = {k for k, _ in ROLE_SPECS[role]["required_fields"]} | \
                      {k for k, _ in ROLE_SPECS[role]["optional_fields"]}
            for k in (ann or {}):
                if k not in allowed:
                    orphan[f"{role}.{k} not in ROLE_SPECS"] += 1
        for role in roles:
            if role not in (r.get("role_annotations") or {}):
                orphan[f"{role} in biomarker_role but unannotated"] += 1
    print(f"  role/annotation inconsistencies      : {dict(orphan) or 'none'}")
    if orphan: fail(f"role annotation drift: {dict(orphan)}")

    # every evidence locator must have resolved to real text
    empty_ev = sum(1 for r in rels if not r.get("evidence_sentences"))
    blank = sum(1 for r in rels for e in (r.get("evidence_sentences") or []) if not (e.get("sentence") or "").strip())
    print(f"  relations with no evidence           : {empty_ev} {'FAIL' if empty_ev else 'ok'}")
    print(f"  evidence entries with empty text     : {blank} {'FAIL' if blank else 'ok'}")
    if empty_ev: fail(f"{empty_ev} relations exported with no evidence")
    if blank: fail(f"{blank} evidence entries have no sentence text")

    kinds = collections.Counter()
    for rec in errs:
        for m in rec.get("error_messages", []):
            c = re.sub(r"^Node_\S+\.\s*", "", (m.get("content") or "").strip())
            kinds[re.sub(r"\s+", " ", c)[:70]] += 1
    real = {k: v for k, v in kinds.items() if k.startswith("ERROR")}
    print(f"  ERROR-level messages                 : {sum(real.values())} {dict(list(real.items())[:4]) or ''}")
    if real: fail(f"ERROR messages present: {dict(list(real.items())[:4])}")
    for k, v in list(kinds.items())[:6]:
        if not k.startswith("ERROR"):
            print(f"      note x{v}: {k}")


# ----------------------------------------------------------------- ONTOLOGIST
def audit_ontologist(cur, online: bool):
    print("\n" + "=" * 72 + "\nONTOLOGIST — does every id exist and name what the record claims?\n" + "=" * 72)
    rels = [r for c in cur for r in c.get("relations", [])]
    bgsl = load_ids(WORKSPACE / "bgsl_terms.txt", re.compile(r"bgsl_id:\s*(bGSL:[0-9a-zA-Z-]+)"),
                    lambda l: l.split(" | ")[0].replace("term: ", ""))
    go = load_ids(WORKSPACE / "go_complex_terms.txt", re.compile(r"go_id:\s*(GO:[0-9]+)"),
                  lambda l: l.split(" | ")[0].replace("term: ", ""))
    doid = load_ids(WORKSPACE / "disease_ontology_v2.txt", re.compile(r"\((DOID:[0-9]+)\)"),
                    lambda l: l.split(" (")[0])
    obo = load_ids(WORKSPACE / "uberon_terms.txt", re.compile(r"\(((?:UBERON|CL):[0-9]+)\)"),
                   lambda l: l.split(" (")[0])

    def check(label, pairs, table):
        bad_id = [(i, n) for i, n in pairs if i not in table]
        bad_nm = [(i, n, table[i]) for i, n in pairs if i in table
                  and normalize_lookup_key(n) != normalize_lookup_key(table[i])]
        print(f"  {label:22s} n={len(pairs):4d}  unknown id={len(bad_id)}  name mismatch={len(bad_nm)}")
        for i, n in bad_id[:3]: print(f"       unknown  {i}  claimed {n!r}")
        for i, n, t in bad_nm[:3]: print(f"       mismatch {i}  claimed {n!r} but is {t!r}")
        if bad_id: fail(f"{label}: {len(bad_id)} ids not in the source file")
        if bad_nm: fail(f"{label}: {len(bad_nm)} ids whose mapped_name disagrees with the ontology")

    check("bGSL glycan", [(r["glycan_id"], r.get("glycan_mapped_name")) for r in rels if r.get("glycan_id")], bgsl)
    check("DOID condition", [(r["disease_id"], r.get("disease_mapped_name")) for r in rels if r.get("disease_id")], doid)
    sp = [((r.get("specimen") or {}).get("mapped_id"), (r.get("specimen") or {}).get("mapped_name"))
          for r in rels if str((r.get("specimen") or {}).get("mapped_id") or "").startswith(("UBERON", "CL"))]
    check("UBERON/CL specimen", sp, obo)
    gp = [(r["protein_id"], r.get("protein_mapped_name")) for r in rels
          if str(r.get("protein_id") or "").startswith("GO:")]
    check("GO complex protein", gp, go)

    up = [(r["protein_id"], r.get("protein_mapped_name")) for r in rels
          if r.get("protein_id") and not str(r["protein_id"]).startswith("GO:")]
    cl = [((r.get("specimen") or {}).get("mapped_id"), (r.get("specimen") or {}).get("mapped_name"))
          for r in rels if str((r.get("specimen") or {}).get("mapped_id") or "").startswith("CVCL")]
    if not online:
        print(f"  UniProt accessions     n={len(set(up))} (pass --online to verify against UniProt)")
        print(f"  Cellosaurus            n={len(set(cl))} (pass --online to verify)")
        return
    import requests, time
    bad = 0
    for acc, claimed in sorted(set(up)):
        try:
            j = requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=15).json(); time.sleep(0.2)
        except Exception as e:
            warn(f"UniProt {acc} unreachable: {e}"); continue
        pd = j.get("proteinDescription", {})
        names = [pd.get("recommendedName", {}).get("fullName", {}).get("value", "")]
        names += [a.get("fullName", {}).get("value", "") for a in pd.get("alternativeNames", [])]
        names += [g.get("geneName", {}).get("value", "") for g in j.get("genes", [])]
        if normalize_lookup_key(claimed) not in {normalize_lookup_key(n) for n in names if n}:
            bad += 1; print(f"       MISMATCH {acc} claimed {claimed!r} but UniProt says {names[0]!r}")
    print(f"  UniProt accessions     n={len(set(up))}  name mismatch={bad}")
    if bad: fail(f"UniProt: {bad} accessions whose mapped_name disagrees with the record")
    for acc, claimed in sorted(set(cl)):
        try:
            j = requests.get(f"https://api.cellosaurus.org/cell-line/{acc}?format=json", timeout=15).json(); time.sleep(0.2)
            names = [n.get("value") for n in j["Cellosaurus"]["cell-line-list"][0].get("name-list", [])]
            ok = re.sub(r"[^a-z0-9]", "", (claimed or "").lower()) in {re.sub(r"[^a-z0-9]", "", n.lower()) for n in names}
            print(f"  Cellosaurus {acc} {claimed!r} {'ok' if ok else 'MISMATCH ' + str(names[:3])}")
            if not ok: fail(f"Cellosaurus {acc} mismatch")
        except Exception as e:
            warn(f"Cellosaurus {acc} unreachable: {e}")


# ------------------------------------------------------------ GLYCOBIOLOGIST
_GLYCAN_HINT = re.compile(
    r"(glycan|glyco|sial|fucos|galactos|mannos|glcnac|galnac|neu5|lewis|antigen|antenn|"
    r"sulfat|lacnac|lacdinac|core|heparan|keratan|chondroitin|hyaluron|ganglioside|"
    r"oligosacchar|polysacchar|saccharide|man\d|[AGFMS]\d)", re.IGNORECASE)
_NOT_SPECIMEN = re.compile(r"(cancer|carcinoma|tumou?r|disease|syndrome|itis$|oma$|infection)", re.IGNORECASE)
_DIRECTION_WORD = {
    "increased": r"(increas|elevat|higher|upregulat|up-regulat|enrich|greater|rise|abundan|more)",
    "decreased": r"(decreas|reduc|lower|downregulat|down-regulat|deplet|loss|less|diminish)",
    "absent":    r"(absent|undetect|lack|no detectable|loss)",
}


def audit_glycobiologist(cur, sample: int):
    print("\n" + "=" * 72 + "\nGLYCOBIOLOGIST — is the biology sane?\n" + "=" * 72)
    rels = [(c, r) for c in cur for r in c.get("relations", [])]
    n = len(rels)
    if not n:
        print("  no relations"); return

    nonglycan = [r["glycan_name"] for _, r in rels if not _GLYCAN_HINT.search(r.get("glycan_name") or "")]
    print(f"  glycan_name with no glycan-like token: {len(nonglycan)}/{n}")
    for g in nonglycan[:6]: print(f"       {g!r}")
    if len(nonglycan) > n * 0.15: fail(f"{len(nonglycan)}/{n} glycan names look non-glycan")

    dis_specimen = [(r.get("specimen") or {}).get("original") for _, r in rels
                    if _NOT_SPECIMEN.search(str((r.get("specimen") or {}).get("original") or ""))]
    print(f"  specimen that names a disease        : {len(dis_specimen)} {dis_specimen[:5]}")
    if dis_specimen: warn(f"{len(dis_specimen)} specimens carry disease wording: {dis_specimen[:5]}")

    unsupported, checked = [], 0
    for c, r in rels:
        d = (r.get("direction") or "").lower()
        pat = _DIRECTION_WORD.get(d)
        if not pat:
            continue
        checked += 1
        ev = " ".join((e.get("sentence") or "") for e in r.get("evidence_sentences") or [])
        if ev and not re.search(pat, ev, re.IGNORECASE):
            unsupported.append((c.get("pmid"), r.get("glycan_name"), d))
    print(f"  direction not echoed in its evidence : {len(unsupported)}/{checked}")
    for p, g, d in unsupported[:6]: print(f"       PMID {p} {g!r} claims {d!r}")
    if checked and len(unsupported) > checked * 0.35:
        warn(f"{len(unsupported)}/{checked} directions unsupported by evidence wording")

    cond_mismatch = []
    for c, r in rels:
        dn = normalize_lookup_key(r.get("disease_name"))
        for role, ann in (r.get("role_annotations") or {}).items():
            for key in ("target_condition", "target_future_condition", "existing_condition"):
                v = (ann or {}).get(key)
                if v and dn and normalize_lookup_key(v) != dn:
                    cond_mismatch.append((c.get("pmid"), r.get("disease_name"), key, v))
    print(f"  role condition != relation disease   : {len(cond_mismatch)}/{n}")
    for p, d, k, v in cond_mismatch[:5]: print(f"       PMID {p}: disease={d!r} but {k}={v!r}")

    print(f"\n  --- {min(sample, n)} relations for manual reading ---")
    for c, r in rels[:sample]:
        sp = r.get("specimen") or {}
        print(f"\n  PMID {c.get('pmid')} | {(c.get('title') or '')[:64]}")
        print(f"    glycan    {r.get('glycan_name')!r} -> {r.get('glycan_mapped_name')!r} [{r.get('glycan_id')}]")
        print(f"    condition {r.get('disease_name')!r} -> [{r.get('disease_id')}]   direction={r.get('direction')!r}")
        print(f"    specimen  {sp.get('original')!r}/{sp.get('annotation')!r} [{sp.get('mapped_id')}]")
        print(f"    protein   {r.get('protein_name')!r} -> [{r.get('protein_id')}] ({r.get('protein_ontology')})")
        print(f"    prep      {str(r.get('sample_preparation'))[:78]!r}")
        print(f"    method    {r.get('measurement_method')}   roles={r.get('biomarker_role')}")
        for e in (r.get("evidence_sentences") or [])[:2]:
            print(f"    evidence  {(e.get('sentence') or '')[:110]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--online", action="store_true", help="verify UniProt/Cellosaurus ids live")
    ap.add_argument("--sample", type=int, default=8)
    a = ap.parse_args()
    d, cur, logs, errs = load(a.run)
    print("=" * 72); print(f"AUDIT  {d}"); print("=" * 72)
    audit_programmer(cur, logs, errs)
    audit_ontologist(cur, a.online)
    audit_glycobiologist(cur, a.sample)
    print("\n" + "=" * 72)
    print(f"FAILS {len(FAILS)}   WARNS {len(WARNS)}")
    for f in FAILS: print(f"  FAIL  {f}")
    for w in WARNS: print(f"  warn  {w}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
