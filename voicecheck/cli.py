"""Command line entry point: python3 -m voicecheck run case.json"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import checks as checks_mod
from . import ingest as ingest_mod
from . import report as report_mod
from . import trace as trace_mod


def _bundled_root() -> Path | None:
    """Where the examples shipped inside the wheel were installed, if anywhere.

    The examples live in the repo at examples/, and the wheel carries the same
    files under share/voicecheck/ so the command in the README works straight
    after pip install, without a clone.
    """
    roots = []
    try:
        import sysconfig
        roots.append(Path(sysconfig.get_path("data")) / "share" / "voicecheck")
    except Exception:
        pass
    roots.append(Path(sys.executable).resolve().parent.parent / "share" / "voicecheck")
    roots.append(Path(sys.prefix) / "share" / "voicecheck")
    for root in roots:
        if root.is_dir():
            return root
    return None


def _resolve(p: str) -> Path:
    """The path as given, or the same path inside the installed examples."""
    path = Path(p)
    if path.exists():
        return path
    root = _bundled_root()
    if root is not None:
        candidate = root / p
        if candidate.exists():
            return candidate
    return path


def _load_many(paths: list[str]) -> list[trace_mod.Trace]:
    out = []
    for p in paths:
        path = _resolve(p)
        if path.is_dir():
            out.extend(trace_mod.load(f) for f in sorted(path.glob("*.json")))
        else:
            out.append(trace_mod.load(path))
    return out


def cmd_run(args) -> int:
    traces = _load_many(args.paths)
    if not traces:
        # An empty directory, or a path that matched nothing, used to print
        # nothing and exit 0: a run that checked no call at all read as a pass.
        print(f"voicecheck: no trace files found in {' '.join(args.paths)}", file=sys.stderr)
        return 2
    reports = []
    for t in traces:
        if args.expect:
            t.expect = json.loads(Path(args.expect).read_text(encoding="utf-8"))
        reports.append(checks_mod.evaluate(t, {"max_response_ms": args.max_response_ms}))
    if args.json:
        print(json.dumps(reports if len(reports) > 1 else reports[0], ensure_ascii=False, indent=2))
    else:
        print("\n\n".join(report_mod.render_text(r) for r in reports))
    if args.markdown:
        Path(args.markdown).write_text("\n\n".join(report_mod.render_markdown(r) for r in reports) + "\n",
                                       encoding="utf-8")
    return 0 if all(r["ok"] for r in reports) else 1


def _regressions(result: dict) -> list[str]:
    """Everything that got worse between the two runs, in plain lines."""
    out: list[str] = []
    for row in result["rows"]:
        if row.get("broken"):
            out.extend(f"{row['call_id']}  new finding  {item}" for item in row["broken"])
        if row["check"] == "(case)" and row["after"] == "missing":
            out.append(f"{row['call_id']}  case is missing from --after")
        elif row["check"] not in ("(case)", "(findings)"):
            if row["after"] == "fail" and row["before"] != "fail":
                out.append(f"{row['call_id']}  {row['check']}: {row['before']} -> fail")
    if result["after_fail"] > result["before_fail"]:
        out.append(f"failing checks rose from {result['before_fail']} to {result['after_fail']}")
    return out


def cmd_compare(args) -> int:
    before = [checks_mod.evaluate(t) for t in _load_many(args.before)]
    after = [checks_mod.evaluate(t) for t in _load_many(args.after)]
    result = report_mod.compare(before, after)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(report_mod.render_compare_text(result))
    if args.markdown:
        Path(args.markdown).write_text(report_mod.render_compare_markdown(result) + "\n", encoding="utf-8")
    if not args.fail_on_regression:
        return 0
    regressions = _regressions(result)
    if not regressions:
        return 0
    print("\nregressions:", file=sys.stderr)
    for line in regressions:
        print(f"  {line}", file=sys.stderr)
    return 1


def cmd_ingest(args) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for path_str in args.paths:
        path = Path(path_str)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            print(f"voicecheck: cannot read {path}: {exc}", file=sys.stderr)
            return 2
        except json.JSONDecodeError as exc:
            print(f"voicecheck: {path.name} is not valid JSON: {exc}", file=sys.stderr)
            return 2
        trace, notes = ingest_mod.ingest(args.from_, data)
        if args.audio:
            trace["audio"] = str(Path(args.audio).resolve())
            notes["audio_url"] = None
            notes["audio"] = trace["audio"]
        target = out_dir / f"{trace['call_id']}.json"
        target.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append((target, notes))
        if args.json:
            print(json.dumps(notes, ensure_ascii=False, indent=2))
        else:
            print(f"{path.name} -> {target}")
            print(f"  {notes['turns']} turns, {notes['tool_calls']} tool calls")
            for line in notes["dropped"]:
                print(f"  dropped: {line}")
            for line in notes["warnings"]:
                print(f"  warning: {line}")
            if notes.get("audio_url"):
                print(f"  recording: {notes['audio_url']}")
                print("    download it and pass --audio to have barge-in measured on the file")
            print(f"  {notes['expectations']}")
    if not args.json and written:
        print(f"\nscore it: voicecheck run {written[0][0]}")
    return 0


def cmd_mcp(_args) -> int:
    from . import server

    return server.main()



def cmd_checks(_args) -> int:
    for name, question in checks_mod.CHECKS.items():
        print(f"{name:16} {question}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voicecheck", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="evaluate one trace, or every trace in a directory")
    run.add_argument("paths", nargs="+")
    run.add_argument("--expect", help="a JSON file of expectations to use instead of the trace's own")
    run.add_argument("--json", action="store_true")
    run.add_argument("--markdown", help="also write a markdown report here")
    run.add_argument("--max-response-ms", type=int, default=checks_mod.DEFAULTS["max_response_ms"])
    run.set_defaults(func=cmd_run)

    comp = sub.add_parser("compare", help="before/after on the same cases")
    comp.add_argument("--before", nargs="+", required=True)
    comp.add_argument("--after", nargs="+", required=True)
    comp.add_argument("--json", action="store_true")
    comp.add_argument("--markdown")
    comp.add_argument("--fail-on-regression", action="store_true",
                      help="exit 1 when a case got worse, a check started failing, or a case is missing")
    comp.set_defaults(func=cmd_compare)

    ing = sub.add_parser("ingest", help="turn a platform call export into a trace")
    ing.add_argument("paths", nargs="+")
    ing.add_argument("--from", dest="from_", default="vapi", choices=["vapi", "retell"],
                     help="which platform exported the call")
    ing.add_argument("--out", default=".", help="directory to write the trace into")
    ing.add_argument("--audio", help="a downloaded recording to score barge-in against")
    ing.add_argument("--json", action="store_true")
    ing.set_defaults(func=cmd_ingest)

    serve = sub.add_parser("mcp", help="serve the checks over MCP on stdio")
    serve.set_defaults(func=cmd_mcp)

    listing = sub.add_parser("checks", help="list the checks")
    listing.set_defaults(func=cmd_checks)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (trace_mod.TraceError, ingest_mod.IngestError) as exc:
        # An export the adapter cannot read is a user-facing input error, not a
        # crash: say what is wrong with the export and exit like every other
        # bad input does, instead of printing a traceback.
        print(f"voicecheck: {exc}", file=sys.stderr)
        return 2
