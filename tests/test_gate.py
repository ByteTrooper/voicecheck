"""The CI gate: compare must fail a run when a case got worse."""
import json
import shutil
from pathlib import Path

from voicecheck.cli import main

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "sarvam-loop" / "trace.json"


def _copy_before(tmp_path):
    # The whole case directory: the trace points at its recording, which has to
    # travel with it or the trace will not load.
    before = tmp_path / "before"
    shutil.copytree(EXAMPLE.parent, before)
    return before


def _broken_after(tmp_path):
    """The same call, with the pincode the agent sent now wrong.

    tool_arguments passes on the example trace; this makes it fail, which is
    exactly the regression the gate exists to catch.
    """
    after = tmp_path / "after"
    shutil.copytree(EXAMPLE.parent, after)
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    for call in data.get("tool_calls", []):
        if "pincode" in call.get("arguments", {}):
            call["arguments"]["pincode"] = "560035"
    (after / "trace.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return after


def test_identical_runs_pass_the_gate(tmp_path, capsys):
    before = _copy_before(tmp_path)
    after = tmp_path / "after"
    shutil.copytree(EXAMPLE.parent, after)
    code = main(["compare", "--before", str(before), "--after", str(after), "--fail-on-regression"])
    assert code == 0
    assert "regressions" not in capsys.readouterr().err


def test_a_new_failure_fails_the_gate(tmp_path, capsys):
    before = _copy_before(tmp_path)
    after = _broken_after(tmp_path)
    code = main(["compare", "--before", str(before), "--after", str(after), "--fail-on-regression"])
    captured = capsys.readouterr()
    assert code == 1
    assert "regressions:" in captured.err
    assert "tool_arguments" in captured.err


def test_without_the_flag_a_regression_still_exits_zero(tmp_path):
    before = _copy_before(tmp_path)
    after = _broken_after(tmp_path)
    assert main(["compare", "--before", str(before), "--after", str(after)]) == 0


def test_a_case_missing_from_after_fails_the_gate(tmp_path, capsys):
    before = _copy_before(tmp_path)
    after = tmp_path / "after"
    shutil.copytree(EXAMPLE.parent, after)
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    data["call_id"] = "a-different-call"
    (after / "trace.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    code = main(["compare", "--before", str(before), "--after", str(after), "--fail-on-regression"])
    captured = capsys.readouterr()
    assert code == 1
    assert "missing from --after" in captured.err
