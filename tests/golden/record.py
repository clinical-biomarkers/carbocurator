"""Record a golden cassette and its expected outputs.

    python -m tests.golden.record --mode scripted --name scripted   # offline, hand-written replies
    python -m tests.golden.record --mode live --name live           # GPU box: real Ollama + network

Run it on the BASELINE commit (before the refactor); the replay test then checks every later commit.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from tests.golden import driver
from tests.golden.cassette import Cassette, patched_io
from tests.golden.compare import normalize_curated_list

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["scripted", "live"], required=True)
    ap.add_argument("--name", required=True, help="subdirectory of tests/fixtures/golden/")
    ap.add_argument("--articles", default=str(FIXTURES / "articles.jsonl"))
    args = ap.parse_args(argv)

    problem = driver.check_vectorstores()
    if problem:
        print(f"refusing to record: {problem}", file=sys.stderr)
        return 2

    target = FIXTURES / args.name
    responder = None
    if args.mode == "scripted":
        from tests.golden.scripted import respond as responder
    cassette = Cassette(args.mode, target / "cassette.json", responder=responder)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        with patched_io(cassette):
            driver.run_fixture(Path(args.articles), out)
        normalize_curated_list(out / "curated_list.jsonl")
        expected = target / "expected"
        if expected.exists():
            shutil.rmtree(expected)
        shutil.copytree(out, expected)
    cassette.save()
    print(f"recorded {len(cassette.entries)} calls -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
