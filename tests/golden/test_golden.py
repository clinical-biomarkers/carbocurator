"""Replay every recorded cassette and require identical outputs.

A cassette miss means the pipeline sent a request (prompt text, schema, model params, API query) that
the baseline never sent; the failure message shows a diff against the nearest recorded request.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.golden import driver
from tests.golden.cassette import Cassette, CassetteMiss, patched_io
from tests.golden.compare import compare_dirs, normalize_curated_list

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden"
RECORDINGS = sorted(p.parent for p in FIXTURES.glob("*/cassette.json"))


@pytest.mark.parametrize("recording", RECORDINGS, ids=[p.name for p in RECORDINGS])
def test_replay_reproduces_outputs(recording: Path, tmp_path: Path):
    problem = driver.check_vectorstores()
    if problem:
        pytest.skip(problem)
    cassette = Cassette("replay", recording / "cassette.json")
    out = tmp_path / "out"
    try:
        with patched_io(cassette):
            driver.run_fixture(FIXTURES / "articles.jsonl", out)
    except CassetteMiss:
        pass
    assert not cassette.misses, "requests differ from the baseline:\n" + cassette.report_misses()
    unused = set(cassette.entries) - cassette.used
    assert not unused, f"{len(unused)} recorded calls were never made: {sorted(unused)[:5]}"
    normalize_curated_list(out / "curated_list.jsonl")
    diffs = compare_dirs(recording / "expected", out)
    assert not diffs, "output differs from the baseline:\n" + "\n".join(diffs[:200])
