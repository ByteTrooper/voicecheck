## sarvam-loop-barge-in-01

agent `sarvam-loopback (re-cut for a barge-in)` · 3 turns (2 caller, 1 agent) · 11.4 s · recording 11.7 s (9.1 s speech) · two speakers: 7.4 s caller, 3.7 s agent, 2120 ms together

| check | result | what it saw |
| --- | --- | --- |
| `script` | **pass** | agent mirrored the caller's script on all 1 replies |
| `tool_arguments` | **skip** | this case expects no tool call; the agent made 0 |
| `barge_in` | **fail** | the caller cut in and the agent kept talking for 2378 ms (limit 400 ms) |
| `latency` | **warn** | the trace says 400 ms, but the caller hears silence for 651 ms: the reply starts with 251 ms of non-speech before the first word |
| `answer` | **skip** | no question in this call asked for something a checker can see |
| `content` | **skip** | no wording expectations in this case |

### barge_in: fail

- **turn 2** · the caller cut in and the agent kept talking for 2378 ms (limit 400 ms)
  `{"agent_text": "नमस्ते, मैं आपका अपॉइंटमेंट परसों के लिए शिफ्ट कर देता हूँ।\n", "agent_turn": 1, "yield_ms": 2378}`
- the recording has both voices at once for 2120 ms at 9.0 s, and the agent kept talking 2200 ms after the caller cut in (limit 400 ms)
  `{"agent_after_caller_ms": 2200, "at_ms": 9020, "measured_overlap_ms": 2120, "yield_limit_ms": 400}`

### latency: warn

- **turn 1** · the trace says 400 ms, but the caller hears silence for 651 ms: the reply starts with 251 ms of non-speech before the first word
  `{"audio_gap_ms": 651, "lead_in_ms": 251, "logged_gap_ms": 400, "turns_off_by_more_than_200ms": 1}`

**1 fail · 1 warn · 1 pass · 3 skip**
