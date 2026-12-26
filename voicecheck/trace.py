"""Loading and validating a call trace.

A trace is one JSON file: the turns of a call with millisecond timings, the tool
calls the agent made, and optionally a WAV recording of the same call. The
expectations for the case travel in the same file under "expect", so a case and
its evidence are one artefact and cannot drift apart.
"""
from __future__ import annotations

import datetime as _dt
import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

SPEAKERS = {"caller", "agent", "system"}

# Unicode block ranges that matter for the languages this was built around.
_SCRIPT_RANGES = [
    ("devanagari", 0x0900, 0x097F),
    ("telugu", 0x0C00, 0x0C7F),
    ("latin", 0x0041, 0x024F),
    ("bengali", 0x0980, 0x09FF),
    ("tamil", 0x0B80, 0x0BFF),
    ("kannada", 0x0C80, 0x0CFF),
    ("gujarati", 0x0A80, 0x0AFF),
    ("gurmukhi", 0x0A00, 0x0A7F),
    ("arabic", 0x0600, 0x06FF),
]


class TraceError(ValueError):
    """A trace file that cannot be evaluated, with a message saying why."""


def script_of(text: str) -> dict:
    """Dominant script and its share of the letters in the text.

    Combining marks count towards the script they belong to: a Devanagari vowel
    sign is a mark, and leaving it out makes "है" one letter instead of two.
    """
    counts: dict[str, int] = {}
    last = None
    for ch in unicodedata.normalize("NFC", text or ""):
        mark = unicodedata.category(ch).startswith("M")
        if not ch.isalpha() and not mark:
            continue
        cp = ord(ch)
        for name, lo, hi in _SCRIPT_RANGES:
            if lo <= cp <= hi:
                if mark and last == name:
                    counts[name] = counts.get(name, 0) + 1
                elif not mark:
                    counts[name] = counts.get(name, 0) + 1
                    last = name
                break
    total = sum(counts.values())
    if not total:
        return {"dominant": "none", "share": 0.0, "counts": {}}
    dominant = max(counts, key=counts.get)
    share = counts[dominant] / total
    # Two scripts with a real presence is a code-mixed turn, whichever is bigger.
    if "latin" in counts and counts["latin"] / total >= 0.10 and (total - counts["latin"]) / total >= 0.10:
        return {"dominant": "mixed", "share": share, "counts": counts,
                "major": dominant}
    return {"dominant": dominant, "share": share, "counts": counts}


def latin_share(text: str) -> float:
    """Share of the letters that are Latin: how much of a turn is code-mixed."""
    s = script_of(text)
    total = sum(s["counts"].values())
    return (s["counts"].get("latin", 0) / total) if total else 0.0


STREAM_KEYS = ("caller_end_ms", "stt_final_ms", "llm_first_token_ms", "tts_first_audio_ms")


@dataclass
class Turn:
    speaker: str
    text: str
    start_ms: int
    end_ms: int
    interrupted: bool = False
    index: int = 0
    stream: dict = field(default_factory=dict)

    @property
    def script(self) -> str:
        return script_of(self.text)["dominant"]

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass
class ToolCall:
    name: str
    arguments: dict
    turn: int | None = None
    ok: bool = True
    error: str | None = None


@dataclass
class Trace:
    call_id: str
    turns: list[Turn]
    tool_calls: list[ToolCall] = field(default_factory=list)
    expect: dict = field(default_factory=dict)
    agent: dict = field(default_factory=dict)
    audio: str | None = None
    path: Path | None = None
    call_date: _dt.date | None = None

    @property
    def caller_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.speaker == "caller"]

    @property
    def agent_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.speaker == "agent"]


def _as_ms(value, what: str, i: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TraceError(f"turn {i}: {what} must be a number of milliseconds, got {value!r}")
    return int(round(value))


def parse(data: dict, path: Path | None = None) -> Trace:
    if not isinstance(data, dict):
        raise TraceError("a trace must be a JSON object")
    raw_turns = data.get("turns")
    if not isinstance(raw_turns, list) or not raw_turns:
        raise TraceError("a trace needs a non-empty 'turns' list")
    turns: list[Turn] = []
    last_start = -1
    for i, t in enumerate(raw_turns):
        if not isinstance(t, dict):
            raise TraceError(f"turn {i} is not an object")
        speaker = t.get("speaker")
        if speaker not in SPEAKERS:
            raise TraceError(f"turn {i}: speaker must be one of {sorted(SPEAKERS)}, got {speaker!r}")
        text = t.get("text")
        if not isinstance(text, str):
            raise TraceError(f"turn {i}: text must be a string")
        start = _as_ms(t.get("start_ms"), "start_ms", i)
        end = _as_ms(t.get("end_ms"), "end_ms", i)
        if end < start:
            raise TraceError(f"turn {i}: end_ms {end} is before start_ms {start}")
        if start < last_start:
            raise TraceError(f"turn {i}: turns must be in time order (start_ms {start} after {last_start})")
        last_start = start
        stream = t.get("stream") or {}
        if not isinstance(stream, dict):
            raise TraceError(f"turn {i}: 'stream' must be an object of stage timestamps")
        for key, value in stream.items():
            if key not in STREAM_KEYS:
                raise TraceError(f"turn {i}: unknown stream event {key!r}; "
                                 f"expected one of {sorted(STREAM_KEYS)}")
            _as_ms(value, f"stream.{key}", i)
        turns.append(Turn(speaker=speaker, text=text, start_ms=start, end_ms=end,
                          interrupted=bool(t.get("interrupted", False)), index=i,
                          stream={k: int(round(v)) for k, v in stream.items()}))

    tool_calls: list[ToolCall] = []
    for i, c in enumerate(data.get("tool_calls") or []):
        if not isinstance(c, dict) or not isinstance(c.get("name"), str):
            raise TraceError(f"tool call {i}: needs a 'name'")
        args = c.get("arguments", {})
        if not isinstance(args, dict):
            raise TraceError(f"tool call {i}: 'arguments' must be an object")
        tool_calls.append(ToolCall(name=c["name"], arguments=args,
                                   turn=c.get("turn"), ok=bool(c.get("ok", True)),
                                   error=c.get("error")))

    expect = data.get("expect") or {}
    if not isinstance(expect, dict):
        raise TraceError("'expect' must be an object")

    call_date = None
    raw_date = data.get("call_date")
    if raw_date:
        try:
            call_date = _dt.date.fromisoformat(str(raw_date)[:10])
        except ValueError as exc:
            raise TraceError(f"call_date must be an ISO date, got {raw_date!r}") from exc

    return Trace(call_id=str(data.get("call_id") or (path.stem if path else "call")),
                 turns=turns, tool_calls=tool_calls, expect=expect,
                 agent=data.get("agent") or {}, audio=data.get("audio"),
                 path=path, call_date=call_date)


def load(path: str | Path) -> Trace:
    p = Path(path)
    if not p.exists():
        raise TraceError(f"no such trace file: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TraceError(f"{p.name} is not valid JSON: {exc}") from exc
    trace = parse(data, path=p)
    if trace.audio:
        audio_path = (p.parent / trace.audio).resolve()
        if not audio_path.exists():
            raise TraceError(f"{p.name} points at audio {trace.audio!r}, which is not next to it")
        trace.audio = str(audio_path)
    return trace
