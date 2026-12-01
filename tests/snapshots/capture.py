"""Capture prompt / role / schema snapshots from the CURRENT code into tests/snapshots/*.json.

Run once on the baseline commit; tests/unit_tests/test_snapshots.py then requires every later commit
to reproduce them byte for byte.  python -m tests.snapshots.capture
"""
from __future__ import annotations

import json
from pathlib import Path

from tests.snapshots import current

HERE = Path(__file__).resolve().parent


def main() -> None:
    for name, data in current.collect().items():
        (HERE / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("wrote", name)


if __name__ == "__main__":
    main()
