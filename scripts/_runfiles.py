"""Batch files of a curation run, as the pipeline names them (nodes/export.py).

N07 writes `<stem>_batch_<NNN>.jsonl`. A run folder can also hold files the pipeline never wrote that
still match `<stem>_batch_*.jsonl`, e.g. iCloud sync-conflict copies (`curations_batch_040 2.jsonl`).
Those are a second version of a batch (same articles, possibly different results), so reading them
double-counts articles. Only the pipeline's own names are returned; the rest are reported on stderr.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List


def batch_files(run_dir: Path, stem: str) -> List[Path]:
    """Sorted `<stem>_batch_<digits>.jsonl` files in `run_dir`; warns about look-alikes it skips."""
    pattern = re.compile(rf"{re.escape(stem)}_batch_\d+\.jsonl")
    kept, skipped = [], []
    for p in sorted(Path(run_dir).glob(f"{stem}_batch_*.jsonl")):
        (kept if pattern.fullmatch(p.name) else skipped).append(p)
    if skipped:
        names = ", ".join(repr(p.name) for p in skipped[:5]) + (" ..." if len(skipped) > 5 else "")
        print(f"warning: skipped {len(skipped)} file(s) in {run_dir} not named like "
              f"{stem}_batch_NNN.jsonl (sync-conflict copies?): {names}", file=sys.stderr)
    return kept
