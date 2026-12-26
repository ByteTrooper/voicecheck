"""The checks. Deterministic, no model judge, no network.

Every check returns findings. A finding is one sentence a person can act on,
plus the evidence it came from, so nobody has to re-derive why it fired.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from . import audio as audio_mod
from . import normalize
from .trace import Trace, Turn, latin_share, script_of

STATUS_ORDER = {"fail": 3, "warn": 2, "pass": 1, "skip": 0}

DEFAULTS = {
    "max_response_ms": 1200,      # caller stops talking -> agent starts talking
    "barge_yield_ms": 400,        # caller cuts in -> agent stops
    "code_mix_delta": 0.35,       # how far the agent's English share may drift from the caller's
    "min_overlap_ms": 60,         # ignore rounding-level overlap
}

# Words that only appear in romanised Hindi/Telugu, used to tell Hinglish from English.
_HINGLISH = {
    "hai", "hain", "nahi", "nahin", "kya", "mera", "meri", "aap", "kaise", "theek",
    "chahiye", "karna", "karo", "haan", "ji", "kal", "aaj", "paise", "bhai", "matlab",
    "kripya", "dhanyavad", "shukriya", "boliye", "suniye", "batao", "hoga",
    "undi", "ledu", "cheyyandi", "cheyandi", "kavali", "ela", "enti", "avunu",
    "meeru", "nenu", "repu", "ippudu", "kontha", "chestha", "chestanu",
}

_IDENTIFIER_KINDS = {"phone", "digits", "number", "pincode", "otp", "id"}


@dataclass
class Finding:
    check: str
    status: str
    message: str
    turn: int | None = None
    evidence: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = {"check": self.check, "status": self.status, "message": self.message}
        if self.turn is not None:
            d["turn"] = self.turn
        if self.evidence:
            d["evidence"] = self.evidence
        return d


def arg_kind(name: str, value: object) -> str:
    """What kind of value this argument is, from its name first and its shape second."""
    n = name.casefold()
    if any(k in n for k in ("pincode", "pin_code", "postal", "zip")):
        return "pincode"
    if any(k in n for k in ("otp", "code")) and str(value).isdigit():
        return "otp"
    if any(k in n for k in ("phone", "mobile", "msisdn", "contact")):
        return "phone"
    if any(k in n for k in ("date", "day", "slot", "time", "when")):
        return "date"
    if any(k in n for k in ("name", "customer", "caller", "first", "last")):
        return "name"
    if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
        return "number"
    return "text"


def _caller_before(trace: Trace, turn: Turn) -> Turn | None:
    best = None
    for c in trace.caller_turns:
        if c.index < turn.index and (best is None or c.index > best.index):
            best = c
    return best


def _hinglish_score(text: str) -> float:
    words = {w.strip(".,!?").casefold() for w in text.split()}
    if not words:
        return 0.0
    return len(words & _HINGLISH) / len(words)


# --- script and language ----------------------------------------------------


def check_script(trace: Trace, opts: dict) -> list[Finding]:
    findings: list[Finding] = []
    if not trace.agent_turns:
        return [Finding("script", "skip", "no agent turns to check")]

    expected = trace.expect.get("script")
    problems = 0
    for agent_turn in trace.agent_turns:
        caller = _caller_before(trace, agent_turn)
        if caller is None:
            continue
        cs = script_of(caller.text)
        as_ = script_of(agent_turn.text)
        caller_script = cs.get("major", cs["dominant"])
        agent_script = as_.get("major", as_["dominant"])

        if expected and agent_script != expected:
            findings.append(Finding(
                "script", "fail",
                f"expected a {expected} reply, the agent spoke in {agent_script}",
                agent_turn.index, {"expected_script": expected, "agent_script": agent_script,
                                   "text": agent_turn.text[:160]}))
            problems += 1
            continue

        if caller_script in {"devanagari", "telugu"} and agent_script == "latin":
            findings.append(Finding(
                "script", "fail",
                f"caller spoke {caller_script}, the agent answered in Latin script; "
                "a TTS voice will read that as English, not as Hindi or Telugu",
                agent_turn.index,
                {"caller_script": caller_script, "agent_script": "latin",
                 "caller_text": caller.text[:160], "agent_text": agent_turn.text[:160]}))
            problems += 1
            continue
        if caller_script in {"devanagari", "telugu"} and as_["dominant"] == "mixed":
            findings.append(Finding(
                "script", "warn",
                f"caller spoke {caller_script}, the reply mixes Latin and {caller_script} letters",
                agent_turn.index, {"counts": as_["counts"]}))
            problems += 1
            continue
        if caller_script == "latin" and agent_script in {"devanagari", "telugu"}:
            findings.append(Finding(
                "script", "fail",
                f"caller spoke in Latin script, the agent switched to {agent_script}; "
                "mirror the caller's script, do not guess the language",
                agent_turn.index,
                {"caller_text": caller.text[:160], "agent_text": agent_turn.text[:160]}))
            problems += 1
            continue

        caller_latin = latin_share(caller.text)
        agent_latin = latin_share(agent_turn.text)
        if caller_script == "latin" and _hinglish_score(caller.text) >= 0.08 and _hinglish_score(agent_turn.text) == 0.0:
            findings.append(Finding(
                "script", "warn",
                "caller code-mixed Hindi with English, the reply reads as plain English",
                agent_turn.index,
                {"caller_text": caller.text[:160], "agent_text": agent_turn.text[:160]}))
            problems += 1
        elif caller_latin >= 0.15 and abs(agent_latin - caller_latin) > opts["code_mix_delta"]:
            findings.append(Finding(
                "script", "warn",
                f"code-mixing drifted: caller {caller_latin:.0%} Latin letters, agent {agent_latin:.0%}",
                agent_turn.index,
                {"caller_latin_share": round(caller_latin, 3),
                 "agent_latin_share": round(agent_latin, 3)}))
            problems += 1

    if problems == 0:
        findings.append(Finding(
            "script", "pass",
            f"agent mirrored the caller's script on all {len(trace.agent_turns)} replies"))
    return findings


# --- tool arguments ---------------------------------------------------------


def check_tool_arguments(trace: Trace, opts: dict) -> list[Finding]:
    expected = trace.expect.get("tool_calls") or []
    actual = trace.tool_calls
    findings: list[Finding] = []

    for call in actual:
        if not call.ok:
            findings.append(Finding(
                "tool_arguments", "fail",
                f"the {call.name} call was rejected: {call.error or 'no reason given'}",
                call.turn, {"tool": call.name, "arguments": call.arguments}))
    if not expected:
        return findings + [Finding(
            "tool_arguments", "skip",
            f"this case expects no tool call; the agent made {len(actual)}")]

    problems = 0
    used: set[int] = set()
    for exp in expected:
        name = exp.get("name")
        match = next((i for i, c in enumerate(actual) if c.name == name and i not in used), None)
        if match is None:
            findings.append(Finding(
                "tool_arguments", "fail",
                f"expected a call to {name}, the agent never made one",
                None, {"expected_tool": name, "tools_called": [c.name for c in actual]}))
            problems += 1
            continue
        used.add(match)
        call = actual[match]

        for arg, want in (exp.get("arguments") or {}).items():
            if arg not in call.arguments:
                findings.append(Finding(
                    "tool_arguments", "fail",
                    f"{name} was called without {arg}",
                    call.turn, {"tool": name, "expected": want,
                                "actual_arguments": call.arguments}))
                problems += 1
                continue
            got = call.arguments[arg]
            kind = arg_kind(arg, want)
            want_c, want_applied = normalize.canonical(want, kind, trace.call_date)
            got_c, got_applied = normalize.canonical(got, kind, trace.call_date)

            if str(want) == str(got):
                continue
            if want_c == got_c:
                numeral = [a for a in got_applied if a.endswith("_numerals")]
                if numeral and kind in _IDENTIFIER_KINDS:
                    findings.append(Finding(
                        "tool_arguments", "warn",
                        f"{arg} only matches after converting {' and '.join(numeral)}: "
                        f"{got!r} is the right value in the wrong numerals for a downstream system",
                        call.turn, {"tool": name, "expected": want, "actual": got,
                                    "canonical": got_c, "normalisations": got_applied}))
                    problems += 1
                elif "transliterated" in want_applied or "transliterated" in got_applied:
                    findings.append(Finding(
                        "tool_arguments", "warn",
                        f"{arg} matched after transliteration ({got!r} ~ {want!r}); "
                        "check the spelling the system stored, not just the sound",
                        call.turn, {"tool": name, "expected": want, "actual": got,
                                    "normalisations": got_applied}))
                    problems += 1
                else:
                    findings.append(Finding(
                        "tool_arguments", "pass",
                        f"{arg} matched after normalising ({', '.join(got_applied) or 'format'})",
                        call.turn, {"tool": name, "expected": want, "actual": got,
                                    "canonical": got_c}))
                continue

            findings.append(Finding(
                "tool_arguments", "fail",
                f"{arg} is wrong: the caller said {want!r}, the agent sent {got!r}",
                call.turn, {"tool": name, "expected": want, "actual": got,
                            "expected_canonical": want_c, "actual_canonical": got_c}))
            problems += 1

        extra = set(call.arguments) - set((exp.get("arguments") or {}))
        if extra:
            findings.append(Finding(
                "tool_arguments", "warn",
                f"{name} was also given {', '.join(sorted(extra))}, which this case did not ask for",
                call.turn, {"tool": name, "extra_arguments": sorted(extra)}))
            problems += 1

    if problems == 0:
        findings.append(Finding(
            "tool_arguments", "pass",
            f"{len(expected)} expected call(s) made with the right arguments"))
    return findings


# --- barge-in ---------------------------------------------------------------


def _first_words(text: str, n: int = 4) -> str:
    return " ".join(normalize.text_key(text).split()[:n])


_ACKS = ("haan", "haanji", "ji", "theek", "thik", "okay", "ok", "sorry", "one second",
         "ek second", "suniye", "avunu", "sare", "sari")


def check_barge_in(trace: Trace, opts: dict) -> list[Finding]:
    yield_limit = int(trace.expect.get("barge_in", {}).get("yield_ms", opts["barge_yield_ms"]))
    findings: list[Finding] = []
    problems = 0
    overlaps = 0

    for agent_turn in trace.agent_turns:
        caller = _caller_before(trace, agent_turn)
        if caller and agent_turn.start_ms < caller.end_ms - opts["min_overlap_ms"]:
            overlaps += 1
            talk_over = caller.end_ms - agent_turn.start_ms
            findings.append(Finding(
                "barge_in", "fail",
                f"the agent started {talk_over} ms before the caller finished",
                agent_turn.index,
                {"caller_turn": caller.index, "caller_end_ms": caller.end_ms,
                 "agent_start_ms": agent_turn.start_ms}))

    for caller in trace.caller_turns:
        speaking = [a for a in trace.agent_turns
                    if a.start_ms <= caller.start_ms < a.end_ms]
        for agent_turn in speaking:
            overlaps += 1
            kept_talking = agent_turn.end_ms - caller.start_ms
            if kept_talking > yield_limit:
                findings.append(Finding(
                    "barge_in", "fail",
                    f"the caller cut in and the agent kept talking for {kept_talking} ms "
                    f"(limit {yield_limit} ms)",
                    caller.index,
                    {"agent_turn": agent_turn.index, "yield_ms": kept_talking,
                     "agent_text": agent_turn.text[:160]}))
            else:
                findings.append(Finding(
                    "barge_in", "pass",
                    f"the agent stopped {kept_talking} ms after the caller cut in",
                    caller.index, {"yield_ms": kept_talking}))
            after = next((a for a in trace.agent_turns if a.index > caller.index), None)
            if after and _first_words(after.text) and _first_words(after.text) == _first_words(agent_turn.text):
                findings.append(Finding(
                    "barge_in", "warn",
                    "after being interrupted the agent restarted the same sentence from the top",
                    after.index, {"interrupted_turn": agent_turn.index,
                                  "repeated": _first_words(after.text)}))
                problems += 1
            elif after and after.text.casefold().startswith(_ACKS):
                findings.append(Finding(
                    "barge_in", "pass",
                    "the agent acknowledged the interruption before answering",
                    after.index, {"reply": after.text[:80]}))

    if overlaps == 0:
        if trace.expect.get("barge_in"):
            return [Finding("barge_in", "skip",
                            "the case expects a barge-in, but no turn overlaps in this trace")]
        return [Finding("barge_in", "pass", "no overlapping turns in this call")]

    if problems == 0 and not any(f.status == "fail" for f in findings):
        findings.append(Finding("barge_in", "pass", f"{overlaps} overlap(s), all handled inside the limit"))
    return findings


# --- latency ----------------------------------------------------------------


def check_latency(trace: Trace, opts: dict, segments: list[tuple[int, int]] | None = None) -> list[Finding]:
    limit = int(trace.expect.get("max_response_ms", opts["max_response_ms"]))
    gaps: list[tuple[Turn, Turn, int]] = []
    for agent_turn in trace.agent_turns:
        caller = _caller_before(trace, agent_turn)
        if caller is None:
            continue
        gaps.append((caller, agent_turn, agent_turn.start_ms - caller.end_ms))
    if not gaps:
        return [Finding("latency", "skip", "no caller-to-agent pairs to measure")]

    findings: list[Finding] = []
    values = [g for _, _, g in gaps]
    p50 = int(statistics.median(values))
    p90 = int(sorted(values)[min(len(values) - 1, int(round(0.9 * (len(values) - 1))))])
    worst = max(gaps, key=lambda g: g[2])

    for caller, agent_turn, gap in gaps:
        if gap > limit:
            findings.append(Finding(
                "latency", "fail",
                f"{gap} ms of silence after the caller stopped, {gap - limit} ms over the {limit} ms limit",
                agent_turn.index, {"caller_end_ms": caller.end_ms, "agent_start_ms": agent_turn.start_ms,
                                   "gap_ms": gap, "limit_ms": limit}))
        elif gap > 0.8 * limit:
            findings.append(Finding(
                "latency", "warn",
                f"{gap} ms of silence, close to the {limit} ms limit",
                agent_turn.index, {"gap_ms": gap, "limit_ms": limit}))
        elif gap < 0:
            findings.append(Finding(
                "latency", "warn",
                f"the agent answered {abs(gap)} ms before the caller's turn ended",
                agent_turn.index, {"gap_ms": gap}))

    if segments is not None:
        for caller, agent_turn, gap in gaps:
            audible = audio_mod.first_sound_after(segments, caller.end_ms)
            if audible is None:
                continue
            audio_gap = audible - caller.end_ms
            lead_in = audible - agent_turn.start_ms
            if audio_gap - gap > 200:
                findings.append(Finding(
                    "latency", "warn",
                    f"the trace says {gap} ms, but the caller hears silence for {audio_gap} ms: "
                    f"the reply starts with {lead_in} ms of non-speech before the first word",
                    agent_turn.index, {"logged_gap_ms": gap, "audio_gap_ms": audio_gap,
                                       "lead_in_ms": lead_in}))
                break

    if not any(f.status in {"fail", "warn"} for f in findings):
        findings.append(Finding(
            "latency", "pass",
            f"p50 {p50} ms, p90 {p90} ms, worst {worst[2]} ms (limit {limit} ms)"))
    findings.append(Finding(
        "latency", "pass",
        f"caller-felt latency: p50 {p50} ms, p90 {p90} ms, worst {worst[2]} ms over {len(values)} turns",
        worst[1].index, {"p50_ms": p50, "p90_ms": p90, "max_ms": worst[2], "limit_ms": limit}))
    return findings


# --- content ----------------------------------------------------------------


def check_content(trace: Trace, opts: dict) -> list[Finding]:
    must = trace.expect.get("must_say") or []
    must_not = trace.expect.get("must_not_say") or []
    if not must and not must_not:
        return [Finding("content", "skip", "no wording expectations in this case")]

    findings: list[Finding] = []
    said = {t.index: normalize.text_key(t.text) for t in trace.agent_turns}
    everything = " ".join(said.values())

    for phrase in must:
        if normalize.text_key(phrase) not in everything:
            findings.append(Finding(
                "content", "fail",
                f"the agent never said {phrase!r}",
                None, {"missing": phrase}))
    for phrase in must_not:
        needle = normalize.text_key(phrase)
        hit = next((i for i, text in said.items() if needle in text), None)
        if hit is not None:
            findings.append(Finding(
                "content", "fail",
                f"the agent said {phrase!r}, which this case forbids",
                hit, {"forbidden": phrase}))
    if not findings:
        findings.append(Finding(
            "content", "pass",
            f"wording checks held ({len(must)} required, {len(must_not)} forbidden)"))
    return findings


# --- the report -------------------------------------------------------------

CHECKS = {
    "script": "Did the agent answer in the caller's language and script?",
    "tool_arguments": "Did the tool calls carry the arguments the caller actually gave?",
    "barge_in": "When the caller cut in, did the agent stop?",
    "latency": "How long did the caller wait between their last word and the agent's first?",
    "content": "Did the agent say what the case requires and nothing it forbids?",
}


def evaluate(trace: Trace, opts: dict | None = None) -> dict:
    options = {**DEFAULTS, **(opts or {})}
    segments = None
    audio_note = None
    if trace.audio:
        try:
            samples, rate = audio_mod.read_wav(trace.audio)
            segments = audio_mod.speech_segments(samples, rate)
            audio_note = {"path": trace.audio, "duration_ms": int(len(samples) / rate * 1000),
                          "speech_ms": audio_mod.speech_ms(segments),
                          "speech_segments": len(segments)}
        except audio_mod.AudioError as exc:
            audio_note = {"path": trace.audio, "error": str(exc)}

    findings: list[Finding] = []
    findings += check_script(trace, options)
    findings += check_tool_arguments(trace, options)
    findings += check_barge_in(trace, options)
    findings += check_latency(trace, options, segments)
    findings += check_content(trace, options)

    by_check: dict[str, list[dict]] = {name: [] for name in CHECKS}
    for f in findings:
        by_check.setdefault(f.check, []).append(f.as_dict())

    checks = {}
    for name, items in by_check.items():
        worst = "skip"
        for item in items:
            if STATUS_ORDER[item["status"]] > STATUS_ORDER[worst]:
                worst = item["status"]
        checks[name] = {"status": worst, "findings": items}

    summary = {"fail": 0, "warn": 0, "pass": 0, "skip": 0}
    for state in checks.values():
        summary[state["status"]] += 1

    return {
        "call_id": trace.call_id,
        "agent": trace.agent,
        "turns": len(trace.turns),
        "caller_turns": len(trace.caller_turns),
        "agent_turns": len(trace.agent_turns),
        "duration_ms": max((t.end_ms for t in trace.turns), default=0),
        "audio": audio_note,
        "checks": checks,
        "summary": summary,
        "ok": summary["fail"] == 0,
    }
