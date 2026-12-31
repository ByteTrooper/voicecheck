# voicecheck

[![tests](https://github.com/ByteTrooper/voicecheck/actions/workflows/ci.yml/badge.svg)](https://github.com/ByteTrooper/voicecheck/actions/workflows/ci.yml)

Score a call you already recorded, on your own machine, with no account and no model in the loop: the recording is evidence, and every check either finds something a person can act on or says it had nothing to look at.

An MCP server that scores a voice agent's call traces on the things a transcript hides:

- **which script the agent actually spoke** — a Hindi caller answered in Latin script gets read by the TTS as English;
- **whether the tool call carried the arguments the caller gave** — `५६००३४` and `पाँच छह शून्य शून्य तीन चार` are `560034`, and a pincode that arrives in the wrong numerals is a booking that fails downstream;
- **whether the agent stopped when the caller cut in** — overlap in milliseconds, measured on the recording when the call has one channel per side, inferred when it has one;
- **how long the caller waited for the first word** — p50, p90 and worst, cross-checked against the recording;
- **whether the reply answered the question** — a caller who asked how many days and heard "ठीक है, नोट कर लिया" was not answered, and a transcript cannot tell the difference.

The checks are deterministic. There is no model judge, no network call, and no score out of 100: a check either finds something a person can act on, or it says it had nothing to look at.

It runs on the Python standard library. No dependencies, and you can read all of it in an afternoon.

## The checks

| check | question | needs |
| --- | --- | --- |
| `script` | Did the agent answer in the caller's language and script? | turns with text |
| `tool_arguments` | Did the tool calls carry the arguments the caller actually gave? | `tool_calls` in the trace and in `expect` |
| `barge_in` | When the caller cut in, did the agent stop? | turn timings, plus a recording to confirm them: two channels, or two voices that differ enough |
| `latency` | How long did the caller wait between their last word and the agent's first? | turn timings; optionally audio, and stage events for a streaming pipeline |
| `answer` | Did the reply answer what the caller asked, not just sound like it? | caller turns with text; `expect.answers` to declare a question the words do not give away |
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

## A streamed reply

A batch cascade adds STT, the model and TTS one after another, so the number it logs is the sum of three waits. A streaming pipeline pays the first token of each stage, and the caller hears the reply when the first audio arrives. A turn says which stages streamed:

```json
{"speaker": "agent", "text": "जी हाँ।", "start_ms": 2560, "end_ms": 3400,
 "stream": {"caller_end_ms": 2000, "stt_final_ms": 2180,
            "llm_first_token_ms": 2340, "tts_first_audio_ms": 2560}}
```

`latency` then reports the first word the caller hears - 560 ms here - with what each stage cost (STT 180 ms, model time-to-first-token 160 ms, TTS time-to-first-byte 220 ms), and holds it to `expect.stream_max_response_ms` (800 ms by default) rather than the batch limit. A trace that mixes streamed and batch replies says so instead of averaging two different things.

With a recording, the report also prints the caller-felt number measured from the audio beside the number the pipeline logged. Those disagree more often than not: on the worked example below the pipeline logs 3151 ms and the caller waits 3399 ms, because the reply clip starts with 248 ms of non-speech.

## Install

```bash
pip install voicecheck-mcp
voicecheck checks
```

That is the whole install: standard library only, no API key, no account, nothing to run alongside it. The package is named `voicecheck-mcp` because `voicecheck` on PyPI belongs to another project; the command is still `voicecheck`.

## Run it

```bash
voicecheck run examples/sarvam-loop/trace.json
voicecheck run examples/barge-in/trace.json
voicecheck compare --before old/ --after new/ --fail-on-regression
python3 -m pytest -q          # 97 tests, including a real MCP client over stdio
python3 examples/make_barge_in_case.py     # rebuild the barge-in case from the real clips
```

After `pip install`, the two `voicecheck run examples/...` paths resolve to the copy of the examples that
ships inside the package, so the worked example runs without a clone. The pytest line and the rebuild
script are for a clone of the repo.

As an MCP server:

```bash
voicecheck mcp
```

or in a client's config:

```json
{"mcpServers": {"voicecheck": {"command": "voicecheck", "args": ["mcp"]}}}
```

| MCP tool | what it does |
| --- | --- |
| `list_checks` | the checks and the question each one answers |
| `explain_check` | what one check looks at, needs, and cannot see |
| `ingest_trace` | a Vapi export in, the trace this server scores out, with what the export did not carry |
| `evaluate_trace` | one trace in, a markdown report out |
| `evaluate_traces` | several traces, one report, totals |
| `compare_traces` | before/after: which checks changed, which are still failing |

The report is also returned as structured data, so an agent can act on the findings instead of re-reading the prose.

## Point it at a call you already have

Most teams do not need another place to run their agent. They need the calls they already made to be checked, on a machine they control. `ingest` maps a platform export onto the trace format, and says what it could not carry.

```bash
voicecheck ingest call.json --from vapi --out traces/
voicecheck run traces/vapi-call-001.json
```

Real output, on a synthetic export built from Vapi's documented message shape:

```
call.json -> traces/vapi-call-001.json
  4 turns, 1 tool calls
  dropped: message 3: tool result, which is not a spoken turn
  recording: https://example.invalid/call-001-stereo.wav
    download it and pass --audio to have barge-in measured on the file
  a Vapi export carries no expectations, so script, barge-in and latency are checked and tool arguments and required phrases are not; pass --expect with a JSON file to add them

score it: voicecheck run traces/vapi-call-001.json
```

What the mapping does: `user` and `bot` become `caller` and `agent`, `secondsFromStart` and `duration` become milliseconds, `toolCalls` arguments are parsed from the JSON string Vapi sends, and tool results are dropped as non-speech. What it cannot do: a Vapi export carries no expectations and no recording file, only a URL, so both are named rather than invented.

Retell works the same way, and has one thing Vapi does not: it times every word, so turn boundaries
come from the export instead of a gap heuristic. Two limits worth knowing. Retell calls those word
timestamps an approximation, so a boundary is as good as the platform's timing, not exact. And the
documented call object carries no per-turn interruption flag, so the `interrupted` field on a turn is
not sourced from Retell: for a Retell call, barge-in runs on the recording alone, and without a
recording the check reports what it could not measure instead of guessing.

```bash
voicecheck ingest call.json --from retell --out traces/
```

Both adapters were written against the platforms' documented fields and tested against synthetic exports built from those fields, not against a real call from either platform. The README says that here because it matters: a mapping that has never met a real export may still be wrong in a way a fixture cannot show.

## Fail a CI run

```bash
voicecheck compare --before traces-yesterday/ --after traces-today/ --fail-on-regression
```

Exit 0 when nothing got worse, 1 when a case regressed or went missing, and 2 when the command could not do
the work at all: a trace it cannot load, a platform export it cannot map, or a directory that turned up no
traces. A run that checked nothing exits 2 instead of passing quietly.

Real output from a deliberately broken copy of the worked example, with the pincode the agent sent changed from `560034` to `560035`:

```
regressions:
  sarvam-loop-hinglish-01  tool_arguments: pass -> fail
  sarvam-loop-hinglish-01  new finding  tool_arguments: pincode is wrong: the caller said '560034', the agent sent '560035'
  failing checks rose from 2 to 3
```

The same two lines as a CI step:

```yaml
- run: pip install voicecheck-mcp
- run: voicecheck compare --before baseline/ --after traces/ --fail-on-regression
```

## The worked example

`examples/sarvam-loop/` is one real call, recorded on 26 December 2026 through a loop I built for this test: caller audio from Sarvam TTS (`bulbul:v3`) → Sarvam STT (`saarika:v2.5`) → Sarvam's chat model (`sarvam-105b-conversations`) with three tools → Sarvam TTS back to the caller. `examples/record_loop.py` is the script that made it, and every number in the trace is measured on the machine that ran it.

The call: a Hindi caller moves an appointment to "parso" (day after tomorrow) and gives a pincode as spoken digits; a Telugu caller gives a phone number as spoken Telugu digits; the Hindi caller asks about a refund.

What the run found:

| check | result | what happened |
| --- | --- | --- |
| `script` | pass | Hindi in, Devanagari out; Telugu in, Telugu script out |
| `tool_arguments` | pass | `date` resolved to `2026-12-28` from "parso", `pincode` and `phone` both arrived as ASCII digits from spoken words in two languages |
| `barge_in` | pass, not measured | the loop is half-duplex and uses one TTS voice for both sides, so the mono split refuses (60% held-out accuracy); see `examples/barge-in` for the case that can be measured |
| `latency` | warn | the pipeline logs p50 2212 ms, worst 3151 ms; the recording says the caller waits p50 2331 ms, worst 3399 ms, because the reply clip starts with 248 ms of non-speech |
| `answer` | **fail** | "रिफंड कितने दिन में आ जाएगा?" was answered with "ठीक है, नोट कर लिया" - a duration was asked for and none was given |
| `content` | **fail** | the agent moved the appointment without ever reading the pincode back |

That failure is the point of the repo. The tool call was correct, the language was right, and the call still left a caller unable to tell whether the pincode was heard. A transcript would show a happy conversation.

Two honest notes about this example:

- **The latency is a batch number, not a product number.** This loop waits for STT to finish, then the model, then TTS: 2.2–3.2 s logged, 2.3–3.4 s as the caller hears it. The trace carries no stream events, so the report gives the batch number and says that is what it is; the case's limit is set to 4 s for this loop. The streaming path is measured from a pipeline's own stage events, and there is a test for it but no example: a streaming STT that runs offline on this machine does not exist, and a streaming number I could not measure is worse than one I can.
- **The third reply does not answer the question, and that is now a failure.** The agent said "ठीक है, नोट कर लिया" to "रिफंड कितने दिन में आ जाएगा?". `content` still cannot see it - it is a grep, and the phrase it was told to require was not the missing thing - but `answer` reads the question for what it asks for (a duration, a date, an amount, a yes or a no) and fails the reply that carries none of it. A reply that says it will find out is a warning: honest, but not an answer.

## What it does not do

- **No speaker recognition.** Two paths, and the honest limit of each is in the report. A recording with one channel per side is measured per channel, which is exact and needs no model. A mono recording is split by spectral profile, learned from the trace's own non-overlapping turns, and that split scores itself on speech it was not built from: under 85% it refuses and says so, because the same voice on both sides of a call is common and a coin flip with a decimal point is worse than a `skip`.
- **No model-based language ID.** Script is counted from Unicode ranges, and romanised Hindi/Telugu is spotted with a small word list. Heavy code-mixing inside one sentence can be misread, and a language written in the same script as another (Hindi vs Marathi in Devanagari) is not told apart.
- **Numeral normalisation covers Devanagari and Telugu.** Bengali, Tamil, Kannada and Gujarati numerals are not mapped yet; each is one line in `normalize.py`.
- **Name matching is a consonant skeleton**, so "Harshith", "Harshit" and "हर्षित" agree. Two genuinely different names can collide, which is why that match is reported as a warning, not a pass.
- **The answer check reads shapes, not meaning.** A number next to a unit answers a duration question; it does not make the number right, and a reply that answers a yes-or-no question without saying yes or no is a warning rather than a failure, because "the slot is taken" answers "is the slot free?". Where and who questions are left unjudged.
- **No prosody, no audio quality, no ASR word error rate.** It reads energy, not speech.
- **No per-stage latency unless the trace carries stream events.** Without them the report says what the caller waited, not whether STT, the model or TTS ate it. With them it reports each stage, but it still cannot see inside a stage: a 300 ms model time-to-first-token is a number, not a diagnosis.

## Who was talking

Barge-in is the one check that needs to know who made a sound, not just that a sound happened. Two ways in, and the report always says which one it used:

- **A recording with one channel per side** (what a platform that records both legs gives you). Each channel is measured on its own, so an overlap is a fact about the file: start, length, and how long the agent kept talking after the caller started. `expect.channels` names the mapping, defaulting to caller on 0 and agent on 1.
- **A mono recording.** The trace's own non-overlapping turns label the speech they contain, three one-pole filters turn each 20 ms frame into a low/mid/high energy profile, and every frame is projected onto the line between the two profiles: at one end only the caller, at the other only the agent, in between both. Before any of that is trusted, the profiles are scored on held-out solo speech; below 85% the split refuses, because two similar voices produce two profiles that mean nothing.

`examples/barge-in/` is the case that shows the measurement: real Sarvam TTS voices, the caller on the left channel and the agent on the right, re-cut so the caller talks over the agent - something the half-duplex loop behind the main example cannot produce. The report finds 2120 ms of both voices at once and the agent still talking 2200 ms after the caller cut in.

## Why these checks

I work on Indic voice agents: Hinglish callers, Telugu digits read out loud, tool calls that book things. The failures I kept seeing were not "the bot said something silly". They were a correct-sounding call where the pincode arrived in the wrong numerals, a Hindi caller answered in Latin script, an agent that talked over an interruption, and a caller waiting in silence long enough to hang up. None of those show up in a transcript, and all of them are measurable from a trace.

The sibling repo [local-hindi-voice-bot](https://github.com/ByteTrooper/local-hindi-voice-bot) does this at the text level for one bot with `pipecat eval`. This one is the reusable server: any agent, any trace, called from an MCP client.

## License

MIT
