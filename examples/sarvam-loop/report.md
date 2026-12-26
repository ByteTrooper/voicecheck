## sarvam-loop-hinglish-01

agent `sarvam-loopback (STT saarika -> sarvam-105b -> TTS bulbul)` · 6 turns (3 caller, 3 agent) · 35.4 s · recording 35.8 s (21.6 s speech)

| check | result | what it saw |
| --- | --- | --- |
| `script` | **pass** | agent mirrored the caller's script on all 3 replies |
| `tool_arguments` | **pass** | 2 expected call(s) made with the right arguments |
| `barge_in` | **pass** | no overlapping turns in this call |
| `latency` | **warn** | the trace says 3151 ms, but the caller hears silence for 3399 ms: the reply starts with 248 ms of non-speech before the first word |
| `answer` | **fail** | the caller asked for a number of days, hours or weeks and the reply carried none: no number of days, hours or weeks |
| `content` | **fail** | the agent never said '560034' |

**barge-in was not measured from the recording:** the two sides of this call cannot be told apart from the recording: the profiles place only 60% of their own held-out speech on the right speaker (needs 85%); the same voice is often used for both sides

### latency: warn

- **turn 1** · the trace says 3151 ms, but the caller hears silence for 3399 ms: the reply starts with 248 ms of non-speech before the first word
  `{"audio_gap_ms": 3399, "lead_in_ms": 248, "logged_gap_ms": 3151, "turns_off_by_more_than_200ms": 1}`

### answer: fail

- **turn 5** · the caller asked for a number of days, hours or weeks and the reply carried none: no number of days, hours or weeks
  `{"kind": "duration", "question": "एक बात बताइए, रिफंड कितने दिन में आ जाएगा?", "reason": "no number of days, hours or weeks", "reply": "ठीक है, नोट कर लिया।"}`

### content: fail

- the agent never said '560034'
  `{"missing": "560034"}`

**2 fail · 1 warn · 3 pass · 0 skip**
