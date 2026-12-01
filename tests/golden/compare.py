"""Field-by-field and byte-level comparison of two curation output directories."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

# curated_list.jsonl is bookkeeping with wall-clock timestamps; those keys are dropped before saving
# and comparing. Every other exported file is compared in full.
VOLATILE_LIST_KEYS = ("started_at", "updated_at", "completed_at")


def normalize_curated_list(path: Path) -> None:
    """Strip wall-clock fields from curated_list.jsonl in place."""
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.strip():
            rec = json.loads(raw)
            for k in VOLATILE_LIST_KEYS:
                rec.pop(k, None)
            lines.append(json.dumps(rec, ensure_ascii=False))
    path.write_text("".join(l + "\n" for l in lines), encoding="utf-8")


def _diff(a: Any, b: Any, path: str, out: List[str]) -> None:
    if type(a) is not type(b):
        out.append(f"{path}: type {type(a).__name__} != {type(b).__name__}: {a!r:.200} vs {b!r:.200}")
    elif isinstance(a, dict):
        if list(a.keys()) != list(b.keys()):
            out.append(f"{path}: keys {list(a.keys())} != {list(b.keys())}")
        for k in a.keys() & b.keys():
            _diff(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append(f"{path}: {a!r:.300} != {b!r:.300}")


def compare_dirs(expected: Path, actual: Path) -> List[str]:
    """Every difference between two output dirs, as 'file:line:path: detail' strings."""
    diffs: List[str] = []
    exp_files = sorted(p.name for p in expected.glob("*.jsonl"))
    act_files = sorted(p.name for p in actual.glob("*.jsonl"))
    if exp_files != act_files:
        diffs.append(f"file set: expected {exp_files} got {act_files}")
    for name in sorted(set(exp_files) & set(act_files)):
        e_bytes = (expected / name).read_bytes()
        a_bytes = (actual / name).read_bytes()
        e_lines = e_bytes.decode("utf-8").splitlines()
        a_lines = a_bytes.decode("utf-8").splitlines()
        field_diffs: List[str] = []
        if len(e_lines) != len(a_lines):
            field_diffs.append(f"{name}: {len(e_lines)} lines != {len(a_lines)}")
        for i, (el, al) in enumerate(zip(e_lines, a_lines), start=1):
            _diff(json.loads(el), json.loads(al), f"{name}:{i}:$", field_diffs)
        diffs.extend(field_diffs)
        if not field_diffs and e_bytes != a_bytes:
            diffs.append(f"{name}: parsed JSON equal but bytes differ (key order / formatting)")
    return diffs
