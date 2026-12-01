#!/usr/bin/env python3
"""prepare_corpus.py — make a PubMed abstract dump runnable by the curation pipeline.

Three things a raw dump usually needs before `graph.py` will accept it:

1. `pmid` as a STRING. `INPUT_SCHEMA` requires it; an integer fails validation, and the main loop
   marks such records `error` and skips them — a whole corpus can be rejected silently this way.
2. A `pmcid` field. Without it `node_n02_retrieval` returns immediately and every article is
   curated abstract-only. Full text is the more productive mode (68% vs 45% of articles yielding a
   biomarker in the 4787 run), so this is worth the lookup.
3. List fields as JSON arrays. Dumps vary: in one corpus `keywords` arrived as a pipe-delimited
   string on 9748 records and a proper list on the other 20373. The schema requires an array.
4. Exclusion of PMIDs already curated in a previous run, so a new corpus does not re-do them.

PMCIDs are resolved with batched `esummary`, one request per 200 PMIDs rather than one per PMID.
Validated against a 200-record sample of an already-curated corpus: 120/120 known PMCIDs recovered,
no false positives, no value mismatches. The bare digits are stored (not the `PMC` prefix) because
`node_n02_retrieval` gates on `pmcid.isdigit()`.

Usage
-----
    python scripts/prepare_corpus.py --in data/raw/abstracts/abstracts_30121.jsonl \\
        --out data/raw/abstracts/abstracts_30121_ready.jsonl \\
        --exclude data/raw/abstracts/abstracts_full.jsonl
    python scripts/prepare_corpus.py --in ... --out ... --no-pmcid   # skip the network pass
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).parents[1]
BATCH = 200          # PMIDs per esummary request
SLEEP = 0.4          # stay under the 3 req/s Entrez limit without an API key


def entrez():
    from Bio import Entrez
    Entrez.email = os.getenv("NCBI_EMAIL", "glycan.curator@example.com")
    Entrez.api_key = os.getenv("NCBI_API_KEY") or None
    return Entrez


def read_jsonl(path: Path) -> List[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def fetch_pmcids(pmids: List[str]) -> Dict[str, str]:
    """pmid -> bare PMC digits, for those PubMed links to a PMC record."""
    Entrez = entrez()
    found: Dict[str, str] = {}
    total = (len(pmids) + BATCH - 1) // BATCH
    for i in range(0, len(pmids), BATCH):
        chunk = pmids[i:i + BATCH]
        for attempt in range(3):
            try:
                h = Entrez.esummary(db="pubmed", id=",".join(chunk), retmode="xml")
                recs = Entrez.read(h)
                h.close()
                break
            except Exception as exc:                      # transient Entrez failure
                if attempt == 2:
                    print(f"[WARN] batch {i // BATCH + 1} failed after 3 tries: {exc}", file=sys.stderr)
                    recs = []
                else:
                    time.sleep(2 * (attempt + 1))
        for r in recs:
            pmc = (r.get("ArticleIds") or {}).get("pmc")
            if pmc:
                found[str(r.get("Id"))] = str(pmc).replace("PMC", "").strip()
        done = i // BATCH + 1
        if done % 20 == 0 or done == total:
            print(f"  esummary {done}/{total} batches, {len(found)} PMCIDs so far", flush=True)
        time.sleep(SLEEP)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", type=Path, required=True)
    ap.add_argument("--out", dest="dst", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, action="append", default=[],
                    help="JSONL whose PMIDs should be dropped (repeatable)")
    ap.add_argument("--no-pmcid", action="store_true", help="skip the PMCID lookup")
    args = ap.parse_args()

    records = read_jsonl(args.src)
    print(f"read {len(records)} records from {args.src}")

    # 1. pmid -> str (and pmcid normalised to a string or None)
    coerced = 0
    for r in records:
        if not isinstance(r.get("pmid"), str):
            r["pmid"] = str(r["pmid"]); coerced += 1
        if r.get("pmcid") is not None and not isinstance(r["pmcid"], str):
            r["pmcid"] = str(r["pmcid"])
    print(f"coerced pmid to string on {coerced} records")

    # 2. list fields that arrived as a delimited string -> real arrays
    LIST_FIELDS = ("keywords", "mesh_names", "mesh_uid",
                   "chemical_names", "chemical_rn", "chemical_uid")
    split_counts: Dict[str, int] = {}
    for r in records:
        for key in LIST_FIELDS:
            v = r.get(key)
            if isinstance(v, str):
                # "|" is what this dump uses; fall back to ";" then "," so other dumps work too
                sep = "|" if "|" in v else (";" if ";" in v else ",")
                r[key] = [p.strip() for p in v.split(sep) if p.strip()] if v.strip() else []
                split_counts[key] = split_counts.get(key, 0) + 1
            elif v is None:
                r[key] = []
    if split_counts:
        print(f"split delimited strings into arrays: {split_counts}")

    # 3. drop PMIDs already curated elsewhere
    seen = set()
    for path in args.exclude:
        prev = {str(d["pmid"]) for d in read_jsonl(path)}
        seen |= prev
        print(f"exclude {path.name}: {len(prev)} pmids")
    if seen:
        before = len(records)
        records = [r for r in records if r["pmid"] not in seen]
        print(f"dropped {before - len(records)} already-processed records; {len(records)} remain")

    # 4. PMCIDs
    if args.no_pmcid:
        for r in records:
            r.setdefault("pmcid", None)
        print("skipped PMCID lookup (--no-pmcid)")
    else:
        need = [r["pmid"] for r in records if not r.get("pmcid")]
        print(f"resolving PMCIDs for {len(need)} pmids in batches of {BATCH} ...")
        cache_path = args.dst.with_suffix(".pmcid_cache.json")
        cached = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        missing = [p for p in need if p not in cached]
        print(f"  {len(cached)} from cache, {len(missing)} to fetch")
        found = dict(cached)
        if missing:
            found.update(fetch_pmcids(missing))
            # remember the misses too, so they are not re-queried on the next run
            for p in missing:
                found.setdefault(p, None)
            cache_path.write_text(json.dumps(found), encoding="utf-8")
        found = {k: v for k, v in found.items() if v}
        for r in records:
            r["pmcid"] = r.get("pmcid") or found.get(r["pmid"])
        n = sum(1 for r in records if r.get("pmcid"))
        print(f"PMCID present on {n}/{len(records)} records ({n / max(len(records), 1):.1%})")

    # validate against the real schema before writing, so failures surface here not mid-run
    sys.path.insert(0, str(ROOT / "src"))  # or: pip install -e .
    from carbocurator.schemas import INPUT_SCHEMA
    import jsonschema
    bad = 0
    for r in records:
        try:
            jsonschema.validate(instance=r, schema=INPUT_SCHEMA)
        except jsonschema.ValidationError as exc:
            bad += 1
            if bad <= 3:
                print(f"[SCHEMA] {r.get('pmid')}: {exc.message}", file=sys.stderr)
    if bad:
        raise SystemExit(f"{bad} records still fail INPUT_SCHEMA — not written")

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    with open(args.dst, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(records)} schema-valid records -> {args.dst}")
    print(f"  with pmcid : {sum(1 for r in records if r.get('pmcid'))}")
    print(f"  no abstract: {sum(1 for r in records if not (r.get('abstract') or '').strip())}")


if __name__ == "__main__":
    main()
