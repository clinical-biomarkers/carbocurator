"""Run bookkeeping: the curated-list registry (resume/skip) and input-record validation."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import jsonschema


def line_hash_check(line: str, listf: Path | str, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Register the current article in the curated list and decide whether to process.

    Parameters
    ----------
    line : str
        The raw input line (e.g., from a JSONL queue).
    listf : Path | str
        Path to the curated list JSONL file.

    Returns
    -------
    Dict[str, Any]
        Metadata describing the action to take, including:
        - action: "skip" or "process"
        - record_index: zero-based index within curated_list.jsonl
        - ingest_hash: SHA256 hash of the input line
        - record: the curated list entry (latest version)
    """

    path = Path(listf)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.touch()

    # hash the line to see if already done
    line_hash = hashlib.sha256(line.encode("utf-8")).hexdigest()
    if inputs is None:
        inputs = json.loads(line)
    processing_id = inputs["processing_id"]
    pmid = inputs.get("pmid", "[ERROR_NO_PMID]")

    # load curated list records
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as infile:
        for raw in infile:
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
                records.append(rec)
            except json.JSONDecodeError:
                continue

    match_index: Optional[int] = None
    for idx, rec in enumerate(records):
        if (
            rec.get("processing_id") == processing_id
            and rec.get("pmid") == pmid
        ):
            match_index = idx
            break

    now = datetime.utcnow().isoformat()

    if match_index is not None:
        record = records[match_index]
        if record.get("ingest_hash") == line_hash and record.get("status") in ["completed", "error"]:
            record["article_index"] = match_index
            return {
                "action": "skip",
                "record_index": match_index,
                "ingest_hash": line_hash,
                "record": record,
            }

        # Resume or refresh existing record
        record.setdefault("started_at", record.get("updated_at", now))
        record["status"] = "processing"
        record["ingest_hash"] = line_hash
        record["updated_at"] = now
        records[match_index] = record
    else:
        record = {
            "processing_id": processing_id,
            "pmid": pmid,
            "status": "processing",
            "ingest_hash": line_hash,
            "started_at": now,
            "updated_at": now,
        }
        records.append(record)
        match_index = len(records) - 1

    # refresh article_index for all records to maintain positional ordering
    for idx, rec in enumerate(records):
        rec["article_index"] = idx

    with open(path, "w", encoding="utf-8") as outfile:
        for rec in records:
            outfile.write(json.dumps(rec, ensure_ascii=False) + "\n")

    record = records[match_index]
    return {
        "action": "process",
        "record_index": match_index,
        "ingest_hash": line_hash,
        "record": record,
    }


def update_curated_status(processing_id: str, pmid: Optional[str],
    listf: Path | str, status: str, ingest_hash: Optional[str] = None,) -> bool:
    """Update the curated list entry for a given article."""

    path = Path(listf)
    if not path.exists():
        return False

    updated = False
    records: List[Dict[str, Any]] = []
    now = datetime.utcnow().isoformat()

    with open(path, "r", encoding="utf-8") as infile:
        for raw in infile:
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if (
                rec.get("processing_id") == processing_id
                and (pmid is None or rec.get("pmid") == pmid)
            ):
                rec["status"] = status
                if ingest_hash is not None:
                    rec["ingest_hash"] = ingest_hash
                if status == "completed":
                    rec["completed_at"] = now
                rec["updated_at"] = now
                updated = True

            records.append(rec)

    if not updated:
        return False

    for idx, rec in enumerate(records):
        rec["article_index"] = idx

    with open(path, "w", encoding="utf-8") as outfile:
        for rec in records:
            outfile.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return True


# Provided signature by user (keep exact signature & return)
def validate_schema(json_record: dict, schema: dict) -> str: # Status: okay
    """
    Validate `json_record` against `schema` with jsonschema; returns 'valid' or 'invalid'.

    Parameters
    ----------
    json_record : dict
    schema : dict

    Returns
    -------
    str
        'valid' if ok, else 'invalid'
    """
    try:
        jsonschema.validate(instance=json_record, schema=schema)
        return "valid"
    except jsonschema.ValidationError as e:
        print(f"[Schema Error] {e.message}")
        return "invalid"
