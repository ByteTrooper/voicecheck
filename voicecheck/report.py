"""Rendering a report as something a person reads, and comparing two runs."""
from __future__ import annotations

import json

LABEL = {"fail": "FAIL", "warn": "WARN", "pass": "PASS", "skip": "SKIP"}


def _evidence(evidence: dict) -> str:
    if not evidence:
        return ""
    return json.dumps(evidence, ensure_ascii=False, sort_keys=True)


def render_text(report: dict) -> str:
    lines = []
    head = f"voicecheck: {report['call_id']}"
    agent = (report.get("agent") or {}).get("name")
    if agent:
        head += f"  ({agent})"
    lines.append(head)
    bits = [f"{report['turns']} turns ({report['caller_turns']} caller, {report['agent_turns']} agent)",
            f"{report['duration_ms'] / 1000:.1f} s"]
    audio = report.get("audio")
    if audio and "error" in audio:
        bits.append(f"audio unreadable: {audio['error']}")
    elif audio:
        bits.append(f"recording {audio['duration_ms'] / 1000:.1f} s, {audio['speech_ms'] / 1000:.1f} s speech")
    diar = report.get("diarisation")
    if diar and diar.get("available"):
        bits.append(f"two speakers: {diar['caller_ms'] / 1000:.1f} s caller, "
                    f"{diar['agent_ms'] / 1000:.1f} s agent, {diar['overlap_ms']} ms together")
    lines.append("  " + " · ".join(bits))
    lines.append("")

    diar = report.get("diarisation")
    if diar and not diar.get("available") and audio and "error" not in audio:
        lines.append(f"note  barge-in not measured from the recording: {diar['reason']}")
        lines.append("")

    for name, state in report["checks"].items():
        lines.append(f"{LABEL[state['status']]:4}  {name}")
        for f in state["findings"]:
            where = f"turn {f['turn']}: " if f.get("turn") is not None else ""
            lines.append(f"      {where}{f['message']}")
            ev = _evidence(f.get("evidence", {}))
            if ev:
                lines.append(f"      {ev}")
        lines.append("")

    s = report["summary"]
    lines.append(f"{s['fail']} fail · {s['warn']} warn · {s['pass']} pass · {s['skip']} skip")
    return "\n".join(lines)


def render_markdown(report: dict) -> str:
    lines = [f"## {report['call_id']}", ""]
    agent = (report.get("agent") or {}).get("name")
    meta = []
    if agent:
        meta.append(f"agent `{agent}`")
    meta.append(f"{report['turns']} turns ({report['caller_turns']} caller, {report['agent_turns']} agent)")
    meta.append(f"{report['duration_ms'] / 1000:.1f} s")
    audio = report.get("audio")
    if audio and "error" not in audio:
        meta.append(f"recording {audio['duration_ms'] / 1000:.1f} s ({audio['speech_ms'] / 1000:.1f} s speech)")
    diar = report.get("diarisation")
    if diar and diar.get("available"):
        meta.append(f"two speakers: {diar['caller_ms'] / 1000:.1f} s caller, "
                    f"{diar['agent_ms'] / 1000:.1f} s agent, {diar['overlap_ms']} ms together")
    lines.append(" · ".join(meta))
    lines.append("")
    lines.append("| check | result | what it saw |")
    lines.append("| --- | --- | --- |")
    for name, state in report["checks"].items():
        first = next((f for f in state["findings"] if f["status"] == state["status"]), None)
        seen = first["message"] if first else ""
        lines.append(f"| `{name}` | **{state['status']}** | {seen} |")
    lines.append("")
    diar = report.get("diarisation")
    if diar and not diar.get("available") and report.get("audio") and "error" not in report["audio"]:
        lines.append(f"**barge-in was not measured from the recording:** {diar['reason']}")
        lines.append("")
    for name, state in report["checks"].items():
        problems = [f for f in state["findings"] if f["status"] in {"fail", "warn"}]
        if not problems:
            continue
        lines.append(f"### {name}: {state['status']}")
        lines.append("")
        for f in problems:
            where = f"**turn {f['turn']}** · " if f.get("turn") is not None else ""
            lines.append(f"- {where}{f['message']}")
            ev = f.get("evidence") or {}
            if ev:
                lines.append(f"  `{_evidence(ev)}`")
        lines.append("")
    s = report["summary"]
    lines.append(f"**{s['fail']} fail · {s['warn']} warn · {s['pass']} pass · {s['skip']} skip**")
    return "\n".join(lines)


def _problem_keys(report: dict) -> set[tuple[str, str]]:
    out = set()
    for name, state in report["checks"].items():
        for f in state["findings"]:
            if f["status"] in {"fail", "warn"}:
                out.add((name, f["message"]))
    return out


def compare(before: list[dict], after: list[dict]) -> dict:
    """What changed between two runs of the same cases."""
    b_by = {r["call_id"]: r for r in before}
    a_by = {r["call_id"]: r for r in after}
    rows = []
    for call_id in sorted(set(b_by) | set(a_by)):
        b, a = b_by.get(call_id), a_by.get(call_id)
        if b is None or a is None:
            rows.append({"call_id": call_id, "check": "(case)",
                         "before": "missing" if b is None else b["summary"],
                         "after": "missing" if a is None else a["summary"],
                         "fixed": [], "broken": []})
            continue
        for name in b["checks"]:
            bs = b["checks"][name]["status"]
            as_ = a["checks"][name]["status"]
            if bs == as_:
                continue
            rows.append({"call_id": call_id, "check": name, "before": bs, "after": as_,
                         "fixed": [], "broken": []})
        fixed = _problem_keys(b) - _problem_keys(a)
        broken = _problem_keys(a) - _problem_keys(b)
        if fixed or broken:
            rows.append({"call_id": call_id, "check": "(findings)", "before": "", "after": "",
                         "fixed": sorted(f"{c}: {m}" for c, m in fixed),
                         "broken": sorted(f"{c}: {m}" for c, m in broken)})
    before_fail = sum(r["summary"]["fail"] for r in before)
    after_fail = sum(r["summary"]["fail"] for r in after)
    still = [f"{r['call_id']}/{name}" for r in after for name, s in r["checks"].items() if s["status"] == "fail"]
    return {"rows": rows, "before_fail": before_fail, "after_fail": after_fail,
            "still_failing": still, "cases": len(a_by)}


def render_compare_text(result: dict) -> str:
    lines = [f"before: {result['before_fail']} failing checks over {result['cases']} case(s)",
             f"after:  {result['after_fail']} failing checks over {result['cases']} case(s)", ""]
    for row in result["rows"]:
        if row["check"] == "(findings)":
            for item in row["fixed"]:
                lines.append(f"  fixed   {row['call_id']}  {item}")
            for item in row["broken"]:
                lines.append(f"  broken  {row['call_id']}  {item}")
        else:
            lines.append(f"  {row['call_id']}  {row['check']}: {row['before']} -> {row['after']}")
    if result["still_failing"]:
        lines.append("")
        lines.append("still failing: " + ", ".join(result["still_failing"]))
    else:
        lines.append("")
        lines.append("nothing failing.")
    return "\n".join(lines)


def render_compare_markdown(result: dict) -> str:
    lines = ["## Before and after", "",
             f"- before: **{result['before_fail']}** failing checks",
             f"- after: **{result['after_fail']}** failing checks",
             f"- cases: {result['cases']}", ""]
    if result["rows"]:
        lines += ["| case | check | before | after |", "| --- | --- | --- | --- |"]
        for row in result["rows"]:
            if row["check"] == "(findings)":
                continue
            lines.append(f"| {row['call_id']} | `{row['check']}` | {row['before']} | {row['after']} |")
        lines.append("")
    for row in result["rows"]:
        if row["check"] != "(findings)":
            continue
        for item in row["fixed"]:
            lines.append(f"- fixed: {row['call_id']} · {item}")
        for item in row["broken"]:
            lines.append(f"- broken: {row['call_id']} · {item}")
    if result["still_failing"]:
        lines.append("")
        lines.append("Still failing: " + ", ".join(result["still_failing"]))
    return "\n".join(lines)
