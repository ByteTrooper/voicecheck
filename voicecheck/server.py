"""The MCP server: voice-agent call traces in, eval reports out.

Speaks the Model Context Protocol over stdio, newline-delimited JSON-RPC 2.0,
standard library only. It implements what tools need: initialize, ping,
tools/list, tools/call. Logs go to stderr so stdout stays a clean protocol
stream.

Point an MCP client at:  python3 -m voicecheck.server
"""
from __future__ import annotations

import json
import sys

from . import checks as checks_mod
from . import ingest as ingest_mod
from . import report as report_mod
from . import trace as trace_mod

PROTOCOL_VERSION = "2024-11-05"
from . import __version__ as _pkg_version

SERVER_INFO = {"name": "voicecheck", "version": _pkg_version}

TOOLS = [
    {
        "name": "list_checks",
        "description": "List the checks this server runs and the question each one answers.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "explain_check",
        "description": "What one check looks at, what it needs in the trace, and what it cannot see.",
        "inputSchema": {
            "type": "object",
            "properties": {"check": {"type": "string",
                                     "enum": list(checks_mod.CHECKS)}},
            "required": ["check"],
        },
    },
    {
        "name": "evaluate_trace",
        "description": ("Evaluate one call trace (a JSON file of turns with millisecond timings, "
                        "tool calls, and optional expectations). Returns a markdown report."),
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to the trace JSON file."}},
            "required": ["path"],
        },
    },
    {
        "name": "evaluate_traces",
        "description": "Evaluate several traces (or every *.json in a directory) and return one report.",
        "inputSchema": {
            "type": "object",
            "properties": {"paths": {"type": "array", "items": {"type": "string"}}},
            "required": ["paths"],
        },
    },
    {
        "name": "ingest_trace",
        "description": ("Turn a platform call export (Vapi or Retell) into the trace this server "
                        "scores, without writing it to disk. Returns the trace and what the export "
                        "did not carry, such as a recording or expectations."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "platform": {"type": "string", "enum": list(ingest_mod.PLATFORMS)},
                "call": {"type": "object", "description": "The call export, as JSON."},
            },
            "required": ["platform", "call"],
        },
    },
    {
        "name": "compare_traces",
        "description": ("Before/after: evaluate two sets of traces of the same cases and report which "
                        "checks changed and which are still failing."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "before": {"type": "array", "items": {"type": "string"}},
                "after": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["before", "after"],
        },
    },
]

EXPLAIN = {
    "script": (
        "Compares each agent turn with the caller turn that prompted it: dominant Unicode script, "
        "code-mixing share, and a small romanised-Hindi/Telugu word list. Needs: turns with text. "
        "Cannot see: pronunciation. A reply in the right script can still be read badly by the voice."
    ),
    "tool_arguments": (
        "Compares the arguments of each tool call with what the case says the caller gave, after "
        "normalising digits (Devanagari, Telugu, spoken digit runs), phone formats, dates and "
        "transliterated names. Needs: tool_calls in the trace and tool_calls in expect. "
        "Cannot see: whether the tool did the right thing with a correct argument."
    ),
    "barge_in": (
        "Reads turn timings: agent speech starting before the caller stopped, how long the agent kept "
        "talking after the caller cut in, and whether it restarted the interrupted sentence. With a "
        "recording it also measures the overlap itself: exactly, per channel, when the call has one "
        "channel per side, and by spectral profile on a mono one - where it refuses below 85% "
        "held-out accuracy instead of guessing. Needs: turn timings; optionally audio. "
        "Cannot see: who spoke on a mono recording whose two sides sound alike."
    ),
    "latency": (
        "Time from the caller's last word to the agent's first word, per turn, as p50/p90/worst. "
        "With a recording, it also measures the number the caller actually waits and prints it beside "
        "the logged one. With per-turn stream events (caller_end, stt_final, llm_first_token, "
        "tts_first_audio) it measures a streaming pipeline's first word and what each stage cost. "
        "Needs: turn timings; optionally audio or stream events. Cannot see: inside a stage."
    ),
    "answer": (
        "Reads each caller question for the kind of thing it asks for - a duration, a date, an "
        "amount, a yes or a no - and checks whether the reply that followed carried one. A reply "
        "that says it will find out is a warning, not a pass and not a failure. Deterministic: cue "
        "words, number-and-unit shapes, dates, polarity words. Needs: caller turns with text. "
        "Cannot see: whether the answer was true, and cannot judge a where or a who."
    ),
    "content": (
        "Substring checks on what the agent said: phrases it had to say, phrases it must not. "
        "Needs: must_say / must_not_say in expect. Cannot see: meaning. It is a grep, not a judge."
    ),
}


class ToolError(Exception):
    """Reported to the model as an error result, not a protocol error."""


def _load(paths: list[str]) -> list[trace_mod.Trace]:
    out = []
    for p in paths:
        if not isinstance(p, str) or not p:
            raise ToolError("every path must be a non-empty string")
        try:
            out.append(trace_mod.load(p))
        except trace_mod.TraceError as exc:
            raise ToolError(str(exc)) from exc
    return out


def call_tool(name: str, args: dict) -> tuple[str, dict | None]:
    if name == "list_checks":
        lines = ["| check | question |", "| --- | --- |"]
        lines += [f"| `{c}` | {q} |" for c, q in checks_mod.CHECKS.items()]
        return "\n".join(lines), None

    if name == "explain_check":
        check = args.get("check")
        if check not in EXPLAIN:
            raise ToolError(f"unknown check {check!r}; try one of {sorted(EXPLAIN)}")
        return f"**{check}** — {EXPLAIN[check]}", None

    if name == "evaluate_trace":
        traces = _load([args.get("path")])
        report = checks_mod.evaluate(traces[0])
        return report_mod.render_markdown(report), report

    if name == "evaluate_traces":
        paths = args.get("paths")
        if not isinstance(paths, list) or not paths:
            raise ToolError("paths must be a non-empty array")
        reports = [checks_mod.evaluate(t) for t in _load(paths)]
        text = "\n\n".join(report_mod.render_markdown(r) for r in reports)
        total = {k: sum(r["summary"][k] for r in reports) for k in ("fail", "warn", "pass", "skip")}
        text += f"\n\n**{len(reports)} trace(s): {total['fail']} fail · {total['warn']} warn**"
        return text, {"reports": reports, "summary": total}

    if name == "ingest_trace":
        platform = args.get("platform")
        call = args.get("call")
        if not isinstance(call, dict):
            raise ToolError("call must be the export object itself")
        try:
            trace, notes = ingest_mod.ingest(platform, call)
        except ingest_mod.IngestError as exc:
            raise ToolError(str(exc)) from exc
        summary = (f"{notes['turns']} turns, {notes['tool_calls']} tool calls from {notes['platform']}. "
                   f"{notes['expectations']}.")
        if notes.get("audio_url"):
            summary += f" Recording: {notes['audio_url']} (download it to score barge-in on the file)."
        if notes["dropped"]:
            summary += " Dropped: " + "; ".join(notes["dropped"])
        return summary, {"trace": trace, "notes": notes}

    if name == "compare_traces":
        before, after = args.get("before"), args.get("after")
        if not isinstance(before, list) or not isinstance(after, list) or not before or not after:
            raise ToolError("before and after must both be non-empty arrays of paths")
        result = report_mod.compare([checks_mod.evaluate(t) for t in _load(before)],
                                    [checks_mod.evaluate(t) for t in _load(after)])
        return report_mod.render_compare_markdown(result), result

    raise ToolError(f"unknown tool: {name}")


def handle(msg: dict) -> dict | None:
    """A response, or None for notifications (which must never be answered)."""
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return None

    def ok(result: dict) -> dict:
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def err(code: int, message: str) -> dict:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}

    if method == "initialize":
        return ok({"protocolVersion": PROTOCOL_VERSION,
                   "capabilities": {"tools": {}},
                   "serverInfo": SERVER_INFO})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": TOOLS})
    if method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return err(-32602, "arguments must be an object")
        try:
            text, structured = call_tool(name, args)
        except ToolError as exc:
            return ok({"content": [{"type": "text", "text": str(exc)}], "isError": True})
        result = {"content": [{"type": "text", "text": text}]}
        if structured is not None:
            result["structuredContent"] = structured
        return ok(result)
    return err(-32601, f"method not found: {method}")


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            print(json.dumps({"jsonrpc": "2.0", "id": None,
                              "error": {"code": -32700, "message": f"parse error: {exc}"}}),
                  flush=True)
            continue
        if not isinstance(msg, dict):
            print(json.dumps({"jsonrpc": "2.0", "id": None,
                              "error": {"code": -32600, "message": "invalid request"}}), flush=True)
            continue
        reply = handle(msg)
        if reply is not None:
            print(json.dumps(reply, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
