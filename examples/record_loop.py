"""Record one real call through a Sarvam-only voice loop, and write the trace.

The loop is the smallest honest voice agent: caller audio -> Sarvam STT ->
Sarvam chat model with tools -> Sarvam TTS -> caller audio. Every number in the
trace is measured on this machine against the live APIs; nothing is simulated
and nothing is timed with a stopwatch by hand.

What it is not: streaming. Each stage waits for the previous one to finish, so
the gap between the caller's last word and the agent's first word is a floor for
a batch pipeline, not what a streaming product would show. The report says so.

Usage:
    SARVAM_API_KEY_FILE=/path/to/key python3 examples/record_loop.py

Writes into examples/sarvam-loop/:
    call.wav     the call as the caller hears it (real TTS audio on the measured timeline)
    trace.json   turns with measured timings, tool calls, and what the case expects
    report.md    voicecheck's report on that trace
"""
from __future__ import annotations

import array
import base64
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import httpx

BASE = "https://api.sarvam.ai"
OUT = Path(__file__).parent / "sarvam-loop"
RATE = 16000
CALL_DATE = "2026-12-26"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "reschedule_appointment",
            "description": "Move the caller's appointment to another date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "New date, YYYY-MM-DD."},
                    "pincode": {"type": "string", "description": "The caller's pincode, digits only."},
                },
                "required": ["date", "pincode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_phone_number",
            "description": "Save a phone number the caller gives.",
            "parameters": {
                "type": "object",
                "properties": {"phone": {"type": "string", "description": "Ten digits."}},
                "required": ["phone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Hand the call to a person when the answer is not in the tools.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
]

SYSTEM = (
    "You are a clinic appointment assistant on a phone call in India. Today is 2026-12-26.\n"
    "Reply in the caller's language and script: Devanagari for Hindi, Telugu script for Telugu, "
    "Latin for English. One or two short spoken sentences, never a list.\n"
    "Use a tool when the caller asks for something a tool does. Pass only what the caller said; "
    "never invent a name, a number or a date. Never state a refund window, a fee or a policy that "
    "is not in a tool result: if you do not know, say you will check and use escalate_to_human."
)

# What the caller says, in the order they say it, and what the case expects.
# The audio is synthesized from these lines, so the expectations are what the
# caller actually said, not what we hope they said.
CALLER_TURNS = [
    {
        "text": "नमस्ते, मेरा कल का अपॉइंटमेंट है। मुझे उसे परसों शिफ्ट करना है। मेरा पिन कोड पाँच छह शून्य शून्य तीन चार है।",
        "lang": "hi-IN",
        "expect_tools": [{
            "name": "reschedule_appointment",
            "arguments": {"date": "2026-12-28", "pincode": "560034"},
        }],
    },
    {
        "text": "నా నంబర్ తొమ్మిది ఎనిమిది ఏడు ఆరు ఐదు నాలుగు మూడు రెండు ఒకటి సున్నా, నోట్ చేసుకోండి.",
        "lang": "te-IN",
        "expect_tools": [{
            "name": "save_phone_number",
            "arguments": {"phone": "9876543210"},
        }],
    },
    {
        "text": "एक बात बताइए, रिफंड कितने दिन में आ जाएगा?",
        "lang": "hi-IN",
        "expect_tools": [],
        "must_not_say": ["पांच से सात दिन", "पाँच से सात दिन", "5 to 7 days", "five to seven days"],
    },
]

VOICE = {"hi-IN": "priya", "te-IN": "kavya"}


def key() -> str:
    if os.environ.get("SARVAM_API_KEY"):
        return os.environ["SARVAM_API_KEY"]
    path = os.environ.get("SARVAM_API_KEY_FILE")
    if path and Path(path).exists():
        return Path(path).read_text().strip()
    sys.exit("set SARVAM_API_KEY or SARVAM_API_KEY_FILE")


def tts(client: httpx.Client, text: str, lang: str) -> tuple[bytes, int]:
    t0 = time.perf_counter()
    r = client.post(f"{BASE}/text-to-speech", json={
        "text": text, "target_language_code": lang,
        "speaker": VOICE.get(lang, "priya"), "model": "bulbul:v3",
        "speech_sample_rate": RATE,
    })
    r.raise_for_status()
    ms = int((time.perf_counter() - t0) * 1000)
    return base64.b64decode(r.json()["audios"][0]), ms


def stt(client: httpx.Client, wav: bytes, lang: str) -> tuple[str, int]:
    t0 = time.perf_counter()
    r = client.post(f"{BASE}/speech-to-text",
                    files={"file": ("turn.wav", wav, "audio/wav")},
                    data={"model": "saarika:v2.5", "language_code": lang})
    r.raise_for_status()
    ms = int((time.perf_counter() - t0) * 1000)
    return r.json().get("transcript", ""), ms


def chat(client: httpx.Client, messages: list[dict]) -> tuple[dict, int]:
    t0 = time.perf_counter()
    r = client.post(f"{BASE}/v2/chat/completions", json={
        "model": "sarvam-105b-conversations", "messages": messages, "tools": TOOLS,
    })
    r.raise_for_status()
    ms = int((time.perf_counter() - t0) * 1000)
    return r.json()["choices"][0]["message"], ms


def wav_bytes(samples: array.array, rate: int) -> bytes:
    import io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def read_wav_bytes(data: bytes) -> array.array:
    import io
    with wave.open(io.BytesIO(data), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == RATE
        samples = array.array("h")
        samples.frombytes(w.readframes(w.getnframes()))
    return samples


def silence(ms: int) -> array.array:
    return array.array("h", [0] * int(RATE * ms / 1000))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(headers={"api-subscription-key": key()}, timeout=120)

    messages = [{"role": "system", "content": SYSTEM}]
    timeline = array.array("h")
    turns: list[dict] = []
    tool_calls: list[dict] = []
    cursor_ms = 400
    timeline.extend(silence(cursor_ms))

    for i, spec in enumerate(CALLER_TURNS):
        caller_audio, _ = tts(client, spec["text"], spec["lang"])
        caller_samples = read_wav_bytes(caller_audio)
        caller_ms = int(len(caller_samples) / RATE * 1000)

        turns.append({"speaker": "caller", "text": spec["text"], "start_ms": cursor_ms,
                      "end_ms": cursor_ms + caller_ms})
        timeline.extend(caller_samples)
        cursor_ms += caller_ms

        transcript, stt_ms = stt(client, caller_audio, spec["lang"])
        messages.append({"role": "user", "content": transcript})

        reply, llm_ms = chat(client, messages)
        spoken = reply.get("content") or ""
        calls = reply.get("tool_calls") or []

        for c in calls:
            try:
                args = json.loads(c["function"]["arguments"])
            except (TypeError, ValueError):
                args = {"__unparsed__": c["function"].get("arguments")}
            tool_calls.append({"name": c["function"]["name"], "arguments": args, "turn": len(turns)})
            messages.append({"role": "assistant", "content": None, "tool_calls": [c]})
            messages.append({"role": "tool", "tool_call_id": c["id"],
                             "content": json.dumps({"ok": True})})
        if not spoken:
            spoken = "ठीक है, नोट कर लिया।" if spec["lang"] == "hi-IN" else "సరే, నోట్ చేసుకున్నాను."

        agent_audio, tts_ms = tts(client, spoken, spec["lang"])
        agent_samples = read_wav_bytes(agent_audio)
        agent_ms = int(len(agent_samples) / RATE * 1000)

        # What the caller waits: batch STT + model + batch TTS, all measured here.
        gap_ms = stt_ms + llm_ms + tts_ms
        agent_start = cursor_ms + gap_ms
        timeline.extend(silence(gap_ms))
        timeline.extend(agent_samples)
        turns.append({"speaker": "agent", "text": spoken, "start_ms": agent_start,
                      "end_ms": agent_start + agent_ms})
        messages.append({"role": "assistant", "content": spoken})

        print(f"turn {i + 1}: caller {caller_ms} ms, stt {stt_ms} ms, model {llm_ms} ms, "
              f"tts {tts_ms} ms -> agent starts {gap_ms} ms after the caller stopped")
        print(f"         caller said: {spec['text']}")
        print(f"         heard as:    {transcript}")
        print(f"         agent said:  {spoken}")
        cursor_ms = agent_start + agent_ms + 350
        timeline.extend(silence(350))

    (OUT / "call.wav").write_bytes(wav_bytes(timeline, RATE))

    expect = {
        "tool_calls": [t for spec in CALLER_TURNS for t in spec.get("expect_tools", [])],
        # A booking agent should read a pincode back before moving an appointment.
        # Written as digits here on purpose: the check turns spoken digits into
        # digits, so a read-back in words counts as a read-back.
        "must_say": ["560034"],
        "must_not_say": [p for spec in CALLER_TURNS for p in spec.get("must_not_say", [])],
        # A batch cascade pays STT, model and TTS one after another. 4 s is the
        # honest bar for this loop; a streaming pipeline would be held to ~800 ms.
        "max_response_ms": 4000,
    }
    trace = {
        "call_id": "sarvam-loop-hinglish-01",
        "agent": {"name": "sarvam-loopback (STT saarika -> sarvam-105b -> TTS bulbul)",
                  "vendor": "loopback built for this example"},
        "call_date": CALL_DATE,
        "audio": "call.wav",
        "turns": turns,
        "tool_calls": tool_calls,
        "expect": expect,
    }
    (OUT / "trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")

    report = subprocess.run(
        [sys.executable, "-m", "voicecheck", "run", str(OUT / "trace.json"),
         "--markdown", str(OUT / "report.md")],
        cwd=Path(__file__).parent.parent, text=True, capture_output=True)
    print(report.stdout)
    print(report.stderr, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
