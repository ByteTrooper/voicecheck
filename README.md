# voicecheck

[![tests](https://github.com/ByteTrooper/voicecheck/actions/workflows/ci.yml/badge.svg)](https://github.com/ByteTrooper/voicecheck/actions/workflows/ci.yml)

An MCP server that scores a voice agent's call traces on the four things a transcript hides:

- **which script the agent actually spoke** — a Hindi caller answered in Latin script gets read by the TTS as English;
- **whether the tool call carried the arguments the caller gave** — `५६००३४` and `पाँच छह शून्य शून्य तीन चार` are `560034`, and a pincode that arrives in the wrong numerals is a booking that fails downstream;
- **whether the agent stopped when the caller cut in** — overlap in milliseconds, not a vibe;
- **how long the caller waited for the first word** — p50, p90 and worst, cross-checked against the recording.

The checks are deterministic. There is no model judge, no network call, and no score out of 100: a check either finds something a person can act on, or it says it had nothing to look at.

It runs on the Python standard library. Five modules, no dependencies, and you can read all of it in an afternoon.

## The checks

| check | question | needs |
| --- | --- | --- |
| `script` | Did the agent answer in the caller's language and script? | turns with text |
| `tool_arguments` | Did the tool calls carry the arguments the caller actually gave? | `tool_calls` in the trace and in `expect` |
| `barge_in` | When the caller cut in, did the agent stop? | turn timings that include overlaps |
| `latency` | How long did the caller wait between their last word and the agent's first? | turn timings, optionally audio |
| `content` | Did the agent say what the case requires and nothing it forbids? | `must_say` / `must_not_say` |

A check that cannot see what it needs reports `skip` with the reason, instead of passing quietly. A warning is not a failure: a pincode that only matches after converting Devanagari numerals is the right value in the wrong form, and the report says exactly that.

## A trace

One JSON file per call: turns with millisecond timings, the tool calls the agent made, and the expectations for the case in the same file so the evidence and the claim cannot drift apart.

```json
{
  "call_id": "sarvam-loop-hinglish-01",
  "agent": {"name": "sarvam-loopback"},
  "call_date": "2026-12-26",
  "audio": "call.wav",
  "turns": [
    {"speaker": "caller", "text": "मेरा पिन कोड पाँच छह शून्य शून्य तीन चार है",
     "start_ms": 400, "end_ms": 9701},
    {"speaker": "agent", "text": "मैं आपका अपॉइंटमेंट परसों के लिए शिफ्ट कर देता हूँ",
     "start_ms": 12852, "end_ms": 17630}
  ],
  "tool_calls": [
    {"name": "reschedule_appointment",
     "arguments": {"date": "2026-12-28", "pincode": "560034"}, "turn": 1}
  ],
  "expect": {
    "tool_calls": [{"name": "reschedule_appointment",
                    "arguments": {"date": "2026-12-28", "pincode": "560034"}}],
    "must_say": ["560034"],
    "must_not_say": ["पांच से सात दिन"],
    "max_response_ms": 4000
  }
}
```

`expect` is optional; without it the trace is still checked for script drift, barge-in and latency. `audio` is optional; with it, the logged timings are cross-checked against when sound actually starts.

## Run it

```bash
python3 -m pytest -q          # 39 tests, including a real MCP client over stdio
python3 -m voicecheck run examples/sarvam-loop/trace.json
python3 -m voicecheck compare --before old/ --after new/
```

As an MCP server, in a client's config:

```json
{"mcpServers": {"voicecheck": {
  "command": "python3", "args": ["-m", "voicecheck.server"],
  "cwd": "/path/to/voicecheck"}}}
```

| MCP tool | what it does |
| --- | --- |
| `list_checks` | the checks and the question each one answers |
| `explain_check` | what one check looks at, needs, and cannot see |
| `evaluate_trace` | one trace in, a markdown report out |
| `evaluate_traces` | several traces, one report, totals |
| `compare_traces` | before/after: which checks changed, which are still failing |

The report is also returned as structured data, so an agent can act on the findings instead of re-reading the prose.

## The worked example

`examples/sarvam-loop/` is one real call, recorded on 26 December 2026 through a loop I built for this test: caller audio from Sarvam TTS (`bulbul:v3`) → Sarvam STT (`saarika:v2.5`) → Sarvam's chat model (`sarvam-105b-conversations`) with three tools → Sarvam TTS back to the caller. `examples/record_loop.py` is the script that made it, and every number in the trace is measured on the machine that ran it.

The call: a Hindi caller moves an appointment to "parso" (day after tomorrow) and gives a pincode as spoken digits; a Telugu caller gives a phone number as spoken Telugu digits; the Hindi caller asks about a refund.

What the run found:

| check | result | what happened |
| --- | --- | --- |
| `script` | pass | Hindi in, Devanagari out; Telugu in, Telugu script out |
| `tool_arguments` | pass | `date` resolved to `2026-12-28` from "parso", `pincode` and `phone` both arrived as ASCII digits from spoken words in two languages |
| `barge_in` | pass, unmeasured | the loop is half-duplex, so no turn overlaps and there is nothing to judge |
| `latency` | warn | p50 2212 ms, worst 3151 ms to the first word, plus 248 ms of non-speech at the start of the reply clip |
| `content` | **fail** | the agent moved the appointment without ever reading the pincode back |

That failure is the point of the repo. The tool call was correct, the language was right, and the call still left a caller unable to tell whether the pincode was heard. A transcript would show a happy conversation.

Two honest notes about this example:

- **The latency is a batch number, not a product number.** This loop waits for STT to finish, then the model, then TTS: 2.2–3.2 s. A streaming pipeline would not pay that, so the case's limit is set to 4 s for this loop. Do not quote this as what a streaming voice agent does.
- **The third reply does not answer the question.** The agent said "ठीक है, नोट कर लिया" to "रिफंड कितने दिन में आ जाएगा?" and voicecheck does not catch it. `content` is a grep, not a judge; it can prove a phrase was said or forbidden, not that an answer answered anything.

## What it does not do

- **No diarisation.** Barge-in is judged from turn timings. A mono recording cannot tell you who spoke, so if your platform does not log turn boundaries, this check reports `skip`.
- **No model-based language ID.** Script is counted from Unicode ranges, and romanised Hindi/Telugu is spotted with a small word list. Heavy code-mixing inside one sentence can be misread, and a language written in the same script as another (Hindi vs Marathi in Devanagari) is not told apart.
- **Numeral normalisation covers Devanagari and Telugu.** Bengali, Tamil, Kannada and Gujarati numerals are not mapped yet; each is one line in `normalize.py`.
- **Name matching is a consonant skeleton**, so "Harshith", "Harshit" and "हर्षित" agree. Two genuinely different names can collide, which is why that match is reported as a warning, not a pass.
- **No prosody, no audio quality, no ASR word error rate.** It reads energy, not speech.
- **No per-stage latency** unless your trace carries it. The report says what the caller waited, not whether STT, the model or TTS ate it.

## Why these four checks

I work on Indic voice agents: Hinglish callers, Telugu digits read out loud, tool calls that book things. The failures I kept seeing were not "the bot said something silly". They were a correct-sounding call where the pincode arrived in the wrong numerals, a Hindi caller answered in Latin script, an agent that talked over an interruption, and a caller waiting in silence long enough to hang up. None of those show up in a transcript, and all of them are measurable from a trace.

The sibling repo [local-hindi-voice-bot](https://github.com/ByteTrooper/local-hindi-voice-bot) does this at the text level for one bot with `pipecat eval`. This one is the reusable server: any agent, any trace, called from an MCP client.

## License

MIT
