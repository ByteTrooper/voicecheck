"""The CLI's error paths: a bad export, or a run that found no calls, is not a pass.

Both used to look like success. An export the adapter could not read raised out of
main() as a Python traceback, and a directory with no traces printed nothing and
exited 0, which in CI is indistinguishable from a clean run.
"""
import json
from pathlib import Path

from voicecheck.cli import main


def test_ingest_says_what_is_wrong_with_the_export(tmp_path, capsys):
    bad = tmp_path / "call.json"
    bad.write_text(json.dumps({"hello": "world"}), encoding="utf-8")

    code = main(["ingest", str(bad), "--from", "vapi", "--out", str(tmp_path / "traces")])

    err = capsys.readouterr().err
    assert code == 2
    assert err.startswith("voicecheck: ")
    assert "artifact.messages" in err
    assert "Traceback" not in err


def test_ingest_says_so_when_the_export_is_the_other_platform(tmp_path, capsys):
    retell = {
        "call_id": "retell-call-001",
        "transcript_with_tool_calls": [
            {"role": "agent", "content": "नमस्ते", "words": [{"word": "नमस्ते", "start": 0.5, "end": 1.1}]},
        ],
    }
    path = tmp_path / "retell.json"
    path.write_text(json.dumps(retell, ensure_ascii=False), encoding="utf-8")

    code = main(["ingest", str(path), "--from", "vapi", "--out", str(tmp_path / "traces")])

    err = capsys.readouterr().err
    assert code == 2
    assert "artifact.messages" in err
    assert "Traceback" not in err


def test_run_with_no_traces_does_not_pass_quietly(tmp_path, capsys):
    empty = tmp_path / "traces"
    empty.mkdir()

    code = main(["run", str(empty)])

    out, err = capsys.readouterr()
    assert code == 2
    assert out == ""
    assert "no trace files found" in err
