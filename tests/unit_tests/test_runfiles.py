"""scripts/_runfiles.batch_files: only the batch names the pipeline writes are read."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from _runfiles import batch_files  # noqa: E402


def test_batch_files_skips_sync_conflict_copies(tmp_path, capsys):
    for name in ("curations_batch_001.jsonl", "curations_batch_002.jsonl", "curations_batch_002 2.jsonl",
                 "runlog_batch_001.jsonl", "curations_batch_x.jsonl"):
        (tmp_path / name).write_text("{}\n", encoding="utf-8")
    got = [p.name for p in batch_files(tmp_path, "curations")]
    assert got == ["curations_batch_001.jsonl", "curations_batch_002.jsonl"]
    err = capsys.readouterr().err
    assert "skipped 2 file(s)" in err and "'curations_batch_002 2.jsonl'" in err


def test_batch_files_is_silent_on_a_clean_run(tmp_path, capsys):
    (tmp_path / "errors_batch_001.jsonl").write_text("", encoding="utf-8")
    assert [p.name for p in batch_files(tmp_path, "errors")] == ["errors_batch_001.jsonl"]
    assert capsys.readouterr().err == ""
