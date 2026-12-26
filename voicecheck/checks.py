"""The checks. Deterministic, no model judge, no network.

Every check returns findings. A finding is one sentence a person can act on,
plus the evidence it came from, so nobody has to re-derive why it fired.
"""
from __future__ import annotations

import array
import statistics
from dataclasses import dataclass, field

from . import answers as answers_mod
from . import audio as audio_mod
from . import diarise as diarise_mod
from . import normalize
from .trace import Trace, Turn, latin_share, script_of

STATUS_ORDER = {"fail": 3, "warn": 2, "pass": 1, "skip": 0}

DEFAULTS = {
    "max_response_ms": 1200,      # caller stops talking -> agent starts talking
    "stream_max_response_ms": 800,  # the same, for a pipeline that streams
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


def check_barge_in(trace: Trace, opts: dict,
                   diarisation: "diarise_mod.Diarisation | None" = None) -> list[Finding]:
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

    measured = _barge_in_from_audio(trace, diarisation, yield_limit, overlaps)

    if overlaps == 0:
        if trace.expect.get("barge_in"):
            return [Finding("barge_in", "skip",
                            "the case expects a barge-in, but no turn overlaps in this trace")] + measured
        return [Finding("barge_in", "pass", "no overlapping turns in this call")] + measured

    if problems == 0 and not any(f.status == "fail" for f in findings):
        findings.append(Finding("barge_in", "pass", f"{overlaps} overlap(s), all handled inside the limit"))
    return findings + measured


def _barge_in_from_audio(trace: Trace, diarisation, yield_limit: int,
                        timing_overlaps: int) -> list[Finding]:
    """What the recording says about who spoke over whom.

    Turn timings are the platform's own claim about when each speaker was
    talking. A diarised recording is evidence: it can show an overlap the
    timings deny, and it can show the timings' overlap never happened.
    """
    if diarisation is None:
        return []
    if not diarisation.available:
        if not trace.audio:
            return []
        return [Finding("barge_in", "skip",
                        f"barge-in could not be measured in the recording: {diarisation.reason}",
                        None, {"diarisation": diarisation.reason})]

    findings: list[Finding] = []
    for overlap in diarisation.overlaps[:5]:
        kept = overlap["agent_after_caller_ms"]
        where = f"{overlap['start_ms'] / 1000:.1f} s"
        if kept > yield_limit:
            findings.append(Finding(
                "barge_in", "fail",
                f"the recording has both voices at once for {overlap['ms']} ms at {where}, "
                f"and the agent kept talking {kept} ms after the caller cut in "
                f"(limit {yield_limit} ms)",
                None, {"measured_overlap_ms": overlap["ms"],
                       "agent_after_caller_ms": kept, "yield_limit_ms": yield_limit,
                       "at_ms": overlap["start_ms"]}))
        else:
            findings.append(Finding(
                "barge_in", "pass",
                f"the caller cut in at {where} and the agent stopped {kept} ms later "
                f"({overlap['ms']} ms of overlap, measured in the recording)",
                None, {"measured_overlap_ms": overlap["ms"], "agent_after_caller_ms": kept}))

    if not diarisation.overlaps:
        findings.append(Finding(
            "barge_in", "pass",
            f"measured in the recording: no moment in {diarisation.frames * 20 / 1000:.1f} s has "
            f"both speakers active ({diarisation.caller_ms / 1000:.1f} s caller, "
            f"{diarisation.agent_ms / 1000:.1f} s agent)",
            None, {"measured_overlap_ms": 0, "caller_ms": diarisation.caller_ms,
                   "agent_ms": diarisation.agent_ms}))

    if timing_overlaps == 0 and diarisation.overlaps:
        findings.append(Finding(
            "barge_in", "warn",
            f"the logged turn timings show no overlap, but the recording has "
            f"{diarisation.overlap_ms} ms of both speakers at once; the timings are wrong",
            None, {"logged_overlaps": 0, "measured_overlap_ms": diarisation.overlap_ms}))
    elif timing_overlaps > 0 and not diarisation.overlaps:
        findings.append(Finding(
            "barge_in", "warn",
            "the turn timings claim an overlap the recording does not have; "
            "check which one the platform actually logged",
            None, {"logged_overlaps": timing_overlaps, "measured_overlap_ms": 0}))
    return findings


# --- latency ----------------------------------------------------------------


def _stream_findings(trace: Trace, opts: dict) -> list[Finding]:
    """First-word latency from a streaming pipeline's own stage events.

    A batch cascade adds up STT, the model and TTS one after another. A streaming
    pipeline pays the first token of each stage, and the caller hears the reply
    as soon as the first audio arrives - so the number to hold it to is the time
    from the caller's last word to the first audio, stage by stage.
    """
    streamed = [t for t in trace.agent_turns if t.stream]
    if not streamed:
        return []

    limit = int(trace.expect.get("stream_max_response_ms", opts["stream_max_response_ms"]))
    rows: list[dict] = []
    for turn in streamed:
        events = turn.stream
        caller = _caller_before(trace, turn)
        caller_end = events.get("caller_end_ms", caller.end_ms if caller else None)
        first_audio = events.get("tts_first_audio_ms")
        if caller_end is None or first_audio is None:
            continue
        row = {"turn": turn.index, "caller_end_ms": caller_end, "first_word_ms": first_audio - caller_end}
        if "stt_final_ms" in events:
            row["stt_ms"] = events["stt_final_ms"] - caller_end
        if "stt_final_ms" in events and "llm_first_token_ms" in events:
            row["model_ttft_ms"] = events["llm_first_token_ms"] - events["stt_final_ms"]
        if "llm_first_token_ms" in events:
            row["tts_ttfb_ms"] = first_audio - events["llm_first_token_ms"]
        rows.append(row)

    if not rows:
        return []

    values = [r["first_word_ms"] for r in rows]
    p50 = int(statistics.median(values))
    p90 = int(sorted(values)[min(len(values) - 1, int(round(0.9 * (len(values) - 1))))])
    worst = max(rows, key=lambda r: r["first_word_ms"])

    findings: list[Finding] = []
    stages = ", ".join(f"{k.replace('_ms', '').replace('_', ' ')} {worst[k]} ms"
                       for k in ("stt_ms", "model_ttft_ms", "tts_ttfb_ms") if k in worst)
    detail = f" (worst turn {worst['turn']}: {stages})" if stages else ""
    if worst["first_word_ms"] > limit:
        findings.append(Finding(
            "latency", "fail",
            f"streaming first word: p50 {p50} ms, p90 {p90} ms, worst {worst['first_word_ms']} ms, "
            f"{worst['first_word_ms'] - limit} ms over the {limit} ms streaming limit{detail}",
            worst["turn"], {"streaming": True, "p50_ms": p50, "p90_ms": p90,
                            "max_ms": worst["first_word_ms"], "limit_ms": limit, "turns": rows}))
    else:
        findings.append(Finding(
            "latency", "pass",
            f"streaming first word: p50 {p50} ms, p90 {p90} ms, worst {worst['first_word_ms']} ms "
            f"(limit {limit} ms){detail}",
            worst["turn"], {"streaming": True, "p50_ms": p50, "p90_ms": p90,
                            "max_ms": worst["first_word_ms"], "limit_ms": limit, "turns": rows}))

    batch_turns = [t for t in trace.agent_turns if not t.stream]
    if batch_turns:
        findings.append(Finding(
            "latency", "warn",
            f"{len(batch_turns)} of {len(trace.agent_turns)} replies have no stage events, so their "
            f"number is a batch cascade and is not comparable to the streaming one",
            None, {"streamed_turns": len(streamed), "batch_turns": len(batch_turns)}))
    return findings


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
        heard: list[tuple[Turn, int, int, int]] = []
        for caller, agent_turn, gap in gaps:
            audible = audio_mod.first_sound_after(segments, caller.end_ms)
            if audible is None:
                continue
            audio_gap = audible - caller.end_ms
            lead_in = audible - agent_turn.start_ms
            heard.append((agent_turn, audio_gap, gap, lead_in))
        late = [h for h in heard if h[1] - h[2] > 200]
        if late:
            agent_turn, audio_gap, gap, lead_in = max(late, key=lambda h: h[1] - h[2])
            findings.append(Finding(
                "latency", "warn",
                f"the trace says {gap} ms, but the caller hears silence for {audio_gap} ms: "
                f"the reply starts with {lead_in} ms of non-speech before the first word",
                agent_turn.index, {"logged_gap_ms": gap, "audio_gap_ms": audio_gap,
                                   "lead_in_ms": lead_in,
                                   "turns_off_by_more_than_200ms": len(late)}))
        if heard:
            heard_values = [h[1] for h in heard]
            logged_values = [h[2] for h in heard]
            findings.append(Finding(
                "latency", "pass",
                f"caller-felt first word, measured in the recording: p50 "
                f"{int(statistics.median(heard_values))} ms, worst {max(heard_values)} ms "
                f"(the pipeline logged p50 {int(statistics.median(logged_values))} ms, "
                f"worst {max(logged_values)} ms over {len(heard)} turn(s))",
                None, {"audio_p50_ms": int(statistics.median(heard_values)),
                       "audio_max_ms": max(heard_values),
                       "logged_p50_ms": int(statistics.median(logged_values)),
                       "logged_max_ms": max(logged_values)}))

    findings.extend(_stream_findings(trace, opts))

    if not any(f.status in {"fail", "warn"} for f in findings):
        findings.append(Finding(
            "latency", "pass",
            f"p50 {p50} ms, p90 {p90} ms, worst {worst[2]} ms (limit {limit} ms)"))
    findings.append(Finding(
        "latency", "pass",
        f"logged turn gaps: p50 {p50} ms, p90 {p90} ms, worst {worst[2]} ms over {len(values)} turns",
        worst[1].index, {"p50_ms": p50, "p90_ms": p90, "max_ms": worst[2], "limit_ms": limit}))
    return findings


# --- answer -----------------------------------------------------------------

_KIND_WORDS = {
    "duration": "a number of days, hours or weeks",
    "date": "a date or a day",
    "amount": "an amount of money",
    "yes_no": "a yes or a no",
}


def check_answer(trace: Trace, opts: dict) -> list[Finding]:
    """Did the reply answer the question, or only sound like it did?

    A case can declare its own questions with ``expect.answers`` -
    ``[{"turn": 4, "kind": "duration"}]`` - for a caller whose wording does not
    carry a cue word. Without that, the questions are read from the caller's own
    turns and the reply that follows each one is judged.
    """
    declared = {}
    for item in trace.expect.get("answers") or []:
        if isinstance(item, dict) and isinstance(item.get("turn"), int):
            declared[item["turn"]] = item.get("kind")

    findings: list[Finding] = []
    judged = 0
    for caller in trace.caller_turns:
        explicit = declared.get(caller.index, "auto")
        if explicit == "auto" and not answers_mod.is_question(caller.text):
            continue
        reply_turn = next((a for a in trace.agent_turns if a.index > caller.index), None)
        if reply_turn is None:
            judged += 1
            findings.append(Finding(
                "answer", "fail",
                "the caller asked something and the call ended without a reply",
                caller.index, {"question": caller.text[:160]}))
            continue

        verdict = answers_mod.judge(caller.text, reply_turn.text, trace.call_date,
                                    None if explicit in {None, "auto"} else explicit)
        if verdict["status"] == "skip":
            continue
        judged += 1
        kind = verdict["kind"]
        wanted = _KIND_WORDS.get(kind, kind)
        evidence = {"kind": kind, "question": caller.text[:160], "reply": reply_turn.text[:160]}
        if verdict["status"] == "pass":
            evidence["found"] = verdict.get("found", "")
            findings.append(Finding(
                "answer", "pass",
                f"the caller asked for {wanted} and the reply carried it ({verdict.get('found', '')})",
                reply_turn.index, evidence))
        elif verdict["status"] == "warn" and verdict.get("deferred_with"):
            evidence["deferred_with"] = verdict["deferred_with"]
            findings.append(Finding(
                "answer", "warn",
                f"the caller asked for {wanted}; the reply did not answer it, it said it would "
                f"find out ({verdict['deferred_with']!r})",
                reply_turn.index, evidence))
        elif verdict["status"] == "warn":
            evidence["reason"] = verdict.get("reason", "")
            findings.append(Finding(
                "answer", "warn",
                "the caller asked a yes-or-no question and the reply carries no yes and no no, "
                "so whether it answered is not judged",
                reply_turn.index, evidence))
        else:
            evidence["reason"] = verdict.get("reason", "")
            findings.append(Finding(
                "answer", "fail",
                f"the caller asked for {wanted} and the reply carried none: {verdict.get('reason', '')}",
                reply_turn.index, evidence))

    if judged == 0:
        return [Finding("answer", "skip",
                        "no question in this call asked for something a checker can see")]
    if not any(f.status in {"fail", "warn"} for f in findings):
        findings.append(Finding("answer", "pass",
                                f"{judged} question(s), each answered with what was asked for"))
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
    "answer": "Did the reply answer what the caller asked, not just sound like it?",
    "content": "Did the agent say what the case requires and nothing it forbids?",
}


def evaluate(trace: Trace, opts: dict | None = None) -> dict:
    options = {**DEFAULTS, **(opts or {})}
    segments = None
    audio_note = None
    samples = None
    channels = None
    rate = 16000
    if trace.audio:
        try:
            channels, rate = audio_mod.read_wav_channels(trace.audio)
            if len(channels) == 1:
                samples = channels[0]
            else:
                samples = array.array("h", [0] * len(channels[0]))
                for i in range(len(samples)):
                    samples[i] = int(sum(c[i] for c in channels) / len(channels))
            segments = audio_mod.speech_segments(samples, rate)
            audio_note = {"path": trace.audio, "duration_ms": int(len(samples) / rate * 1000),
                          "speech_ms": audio_mod.speech_ms(segments),
                          "speech_segments": len(segments)}
        except audio_mod.AudioError as exc:
            audio_note = {"path": trace.audio, "error": str(exc)}

    diarisation = diarise_mod.diarise(trace, samples, rate, channels)

    findings: list[Finding] = []
    findings += check_script(trace, options)
    findings += check_tool_arguments(trace, options)
    findings += check_barge_in(trace, options, diarisation)
    findings += check_latency(trace, options, segments)
    findings += check_answer(trace, options)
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
        "diarisation": ({"available": True, "method": diarisation.method,
                         "caller_ms": diarisation.caller_ms, "agent_ms": diarisation.agent_ms,
                         "overlap_ms": diarisation.overlap_ms,
                         "overlaps": diarisation.overlaps, "both_ms": diarisation.both_ms,
                         "separation": diarisation.separation, "frames": diarisation.frames}
                        if diarisation.available else
                        {"available": False, "reason": diarisation.reason}),
        "checks": checks,
        "summary": summary,
        "ok": summary["fail"] == 0,
    }
