"""Prompts, role specs and grammar schemas must stay byte-identical to the baseline snapshots."""
import json
from pathlib import Path

import pytest

from tests.snapshots import current

SNAP = Path(__file__).resolve().parents[1] / "snapshots"
NOW = current.collect()


@pytest.mark.parametrize("name", ["prompts", "schemas", "roles"])
def test_snapshot_unchanged(name):
    expected = json.loads((SNAP / f"{name}.json").read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(NOW[name], ensure_ascii=False))   # tuples -> lists, as stored
    assert list(actual) == list(expected)
    for key in expected:
        assert actual[key] == expected[key], key
    # key ORDER inside schemas matters for grammar-constrained decoding
    assert json.dumps(actual, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)
