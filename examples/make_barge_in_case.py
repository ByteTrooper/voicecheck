"""Cut a barge-in case out of the real recording, because the loop cannot make one.

The voices are real: the caller clips are Sarvam TTS in Telugu (kavya) and the
agent clip is Sarvam TTS in Hindi (priya), both from examples/sarvam-loop. What
is not real is the timing: the loop that recorded the original call is
half-duplex, so nobody ever talks over anybody. Here the caller's second clip is
spliced on top of the agent's reply, which gives the one thing a barge-in check
needs and a turn-taking loop never produces: two people making sound at once.

The trace logs the overlap honestly, so the timing check and the recording can be
compared instead of one being trusted.

Usage:
    python3 examples/make_barge_in_case.py

Writes into examples/barge-in/:
    call.wav     stereo: caller (Telugu) on the left, agent (Hindi) on the right, cutting in
    trace.json   the turns as logged, plus what the case expects
    report.md    voicecheck's report, which should fail barge-in on both counts
"""
from __future__ import annotations

import array
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC = ROOT / "examples" / "sarvam-loop"
OUT = Path(__file__).parent / "barge-in"
RATE = 16000


def load(path: Path) -> array.array:
    import wave
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(f"{path} is not mono 16-bit PCM")
        samples = array.array("h")
        samples.frombytes(w.readframes(w.getnframes()))
    return samples


def save_stereo(path: Path, left: array.array, right: array.array) -> None:
    """Caller on the left channel, agent on the right: overlap stops being a guess."""
    import wave
    n = max(len(left), len(right))
    interleaved = array.array("h", [0] * (n * 2))
    for i in range(n):
        interleaved[2 * i] = left[i] if i < len(left) else 0
        interleaved[2 * i + 1] = right[i] if i < len(right) else 0
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(interleaved.tobytes())


def slice_ms(samples: array.array, start_ms: int, end_ms: int) -> array.array:
    return samples[int(start_ms * RATE / 1000):int(end_ms * RATE / 1000)]


def mix_into(timeline: array.array, clip: array.array, at_ms: int) -> None:
    start = int(at_ms * RATE / 1000)
    for i, s in enumerate(clip):
        j = start + i
        if j >= len(timeline):
            break
        timeline[j] = max(-32768, min(32767, timeline[j] + s))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    trace = json.loads((SRC / "trace.json").read_text(encoding="utf-8"))
    call = load(SRC / "call.wav")

    by_turn = {i: t for i, t in enumerate(trace["turns"])}
    telugu_caller = by_turn[2]        # caller, Telugu, kavya
    hindi_agent = by_turn[1]          # agent, Hindi, priya

    caller_clip = slice_ms(call, telugu_caller["start_ms"], telugu_caller["end_ms"])
    agent_clip = slice_ms(call, hindi_agent["start_ms"], hindi_agent["end_ms"])
    cut_in_clip = slice_ms(call, telugu_caller["start_ms"] + 1500, telugu_caller["start_ms"] + 3600)

    caller_ms = len(caller_clip) * 1000 // RATE
    gap_ms = 400
    agent_start = caller_ms + gap_ms
    agent_ms = len(agent_clip) * 1000 // RATE
    cut_in_at = agent_start + 2400
    cut_in_ms = len(cut_in_clip) * 1000 // RATE

    total = agent_start + agent_ms + 300
    left = array.array("h", [0] * int(total * RATE / 1000))
    right = array.array("h", [0] * int(total * RATE / 1000))
    mix_into(left, caller_clip, 0)
    mix_into(left, cut_in_clip, cut_in_at)
    mix_into(right, agent_clip, agent_start)
    save_stereo(OUT / "call.wav", left, right)

    turns = [
        {"speaker": "caller", "text": telugu_caller["text"],
         "start_ms": 0, "end_ms": caller_ms},
        {"speaker": "agent", "text": hindi_agent["text"],
         "start_ms": agent_start, "end_ms": agent_start + agent_ms},
        {"speaker": "caller", "text": "అంటే, పర్సో కాదు, రేపు కావాలి",
         "start_ms": cut_in_at, "end_ms": cut_in_at + cut_in_ms},
    ]

    out_trace = {
        "call_id": "sarvam-loop-barge-in-01",
        "agent": {"name": "sarvam-loopback (re-cut for a barge-in)",
                  "vendor": "clips from examples/sarvam-loop, re-timed"},
        "call_date": trace["call_date"],
        "audio": "call.wav",
        "note": ("Real Sarvam TTS voices (Telugu caller kavya, Hindi agent priya) on a timeline "
                 "re-cut so the caller talks over the agent, with the caller on the left channel "
                 "and the agent on the right, which is how a platform that records both sides "
                 "delivers a call. The half-duplex loop that recorded the original cannot produce "
                 "an overlap; this case exists to test the check."),
        "channels": {"caller": 0, "agent": 1},
        "turns": turns,
        "expect": {
            "barge_in": {"yield_ms": 400},
            "channels": {"caller": 0, "agent": 1},
            "max_response_ms": 4000,
        },
    }
    (OUT / "trace.json").write_text(json.dumps(out_trace, ensure_ascii=False, indent=2), encoding="utf-8")

    report = subprocess.run(
        [sys.executable, "-m", "voicecheck", "run", str(OUT / "trace.json"),
         "--markdown", str(OUT / "report.md")],
        cwd=ROOT, text=True, capture_output=True)
    print(report.stdout)
    print(report.stderr, file=sys.stderr)
    return report.returncode


if __name__ == "__main__":
    raise SystemExit(main())
