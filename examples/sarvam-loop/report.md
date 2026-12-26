## sarvam-loop-hinglish-01

agent `sarvam-loopback (STT saarika -> sarvam-105b -> TTS bulbul)` · 6 turns (3 caller, 3 agent) · 35.4 s · recording 35.8 s (21.6 s speech)

| check | result | what it saw |
| --- | --- | --- |
| `script` | **pass** | agent mirrored the caller's script on all 3 replies |
| `tool_arguments` | **pass** | 2 expected call(s) made with the right arguments |
| `barge_in` | **pass** | no overlapping turns in this call |
| `latency` | **warn** | the trace says 3151 ms, but the caller hears silence for 3399 ms: the reply starts with 248 ms of non-speech before the first word |
| `content` | **fail** | the agent never said '560034' |

### latency: warn

- **turn 1** · the trace says 3151 ms, but the caller hears silence for 3399 ms: the reply starts with 248 ms of non-speech before the first word
  `{"audio_gap_ms": 3399, "lead_in_ms": 248, "logged_gap_ms": 3151}`

### content: fail

- the agent never said '560034'
  `{"missing": "560034"}`

**1 fail · 1 warn · 3 pass · 0 skip**
