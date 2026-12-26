"""Command line entry point: python3 -m voicecheck run case.json"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import checks as checks_mod
from . import report as report_mod
from . import trace as trace_mod


def _load_many(paths: list[str]) -> list[trace_mod.Trace]:
    out = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            out.extend(trace_mod.load(f) for f in sorted(path.glob("*.json")))
        else:
            out.append(trace_mod.load(path))
    return out


def cmd_run(args) -> int:
    traces = _load_many(args.paths)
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
    return 0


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
    comp.set_defaults(func=cmd_compare)

    listing = sub.add_parser("checks", help="list the checks")
    listing.set_defaults(func=cmd_checks)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except trace_mod.TraceError as exc:
        print(f"voicecheck: {exc}", file=sys.stderr)
        return 2
