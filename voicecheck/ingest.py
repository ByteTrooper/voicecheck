"""Read a platform's call export and turn it into a trace.

Only field mapping lives here: no network, no vendor SDK. You export the call
from the platform, this maps it onto the trace voicecheck already scores.

Anything the export does not carry is named in the notes rather than invented.
A recording is the usual case: Vapi gives a URL, not a file, so the audio is
reported as a URL for you to download and pass with --audio.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Any

# Roles as the platforms name them, mapped onto the three speakers a trace has.
VAPI_SPEAKERS = {"user": "caller", "bot": "agent", "assistant": "agent", "system": "system"}

# The platforms this can read today. Retell is next; the shape is known.
PLATFORMS = ("vapi",)


class IngestError(ValueError):
    """An export that cannot be mapped, with a message saying why."""


def _seconds_to_ms(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(round(value * 1000))


def _epoch_ms(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(round(value))


def _date_from(value: Any) -> str | None:
    """An ISO date from either an ISO timestamp or epoch milliseconds."""
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()
        except ValueError:
            return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Anything past 10^11 is milliseconds, not seconds.
        seconds = value / 1000.0 if value > 1e11 else float(value)
        return datetime.fromtimestamp(seconds, tz=timezone.utc).date().isoformat()
    return None


def _parse_arguments(raw: Any) -> tuple[dict, bool]:
    """Vapi sends tool arguments as a JSON string, not an object."""
    if isinstance(raw, dict):
        return raw, True
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}, False
        if isinstance(parsed, dict):
            return parsed, True
        return {"raw": raw}, False
    if raw is None:
        return {}, True
    return {"raw": raw}, False


def from_vapi(data: dict) -> tuple[dict, dict]:
    """Map a Vapi call object (or its artifact) onto a trace."""
    if not isinstance(data, dict):
        raise IngestError("a Vapi export must be a JSON object")
    artifact = data.get("artifact") if isinstance(data.get("artifact"), dict) else data
    messages = artifact.get("messages")
    if not isinstance(messages, list) or not messages:
        raise IngestError(
            "this Vapi export has no artifact.messages, so there are no turns to score; "
            "fetch the call with the artifact included"
        )

    dropped: list[str] = []
    warnings: list[str] = []
    pending: list[dict] = []          # turns with the message index they came from
    calls: list[dict] = []            # tool calls with the message index they followed
    last_agent_msg: int | None = None

    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            dropped.append(f"message {i}: not an object")
            continue
        role = message.get("role")
        if role == "tool_calls":
            for call in message.get("toolCalls") or []:
                function = (call or {}).get("function") or {}
                name = function.get("name")
                if not name:
                    dropped.append(f"message {i}: a tool call without a function name")
                    continue
                arguments, ok = _parse_arguments(function.get("arguments"))
                if not ok:
                    warnings.append(
                        f"message {i}: tool call {name!r} arguments are not a JSON object; "
                        "kept as {'raw': ...} so the check reports a mismatch instead of crashing"
                    )
                calls.append({"name": name, "arguments": arguments, "_after": last_agent_msg})
            continue
        if role in ("tool_call_result", "tool"):
            dropped.append(f"message {i}: tool result, which is not a spoken turn")
            continue
        speaker = VAPI_SPEAKERS.get(role)
        if speaker is None:
            dropped.append(f"message {i}: role {role!r} is not a speaker")
            continue
        text = message.get("message")
        if not isinstance(text, str) or not text.strip():
            dropped.append(f"message {i}: empty text")
            continue
        start = _seconds_to_ms(message.get("secondsFromStart"))
        if start is None:
            start = _epoch_ms(message.get("time"))
        if start is None:
            dropped.append(f"message {i}: no timestamp, so it cannot be placed in time")
            continue
        end = None
        duration = message.get("duration")
        if isinstance(duration, (int, float)) and not isinstance(duration, bool):
            end = start + int(round(duration * 1000))
        if end is None:
            t_end, t_start = _epoch_ms(message.get("endTime")), _epoch_ms(message.get("time"))
            if t_end is not None and t_start is not None and t_end >= t_start:
                end = start + (t_end - t_start)
        if end is None or end <= start:
            end = start + 1
            warnings.append(
                f"message {i}: no duration, so the turn is one millisecond long; "
                "barge-in and latency read the recording, not this"
            )
        pending.append({"speaker": speaker, "text": text, "start_ms": start,
                        "end_ms": end, "_msg": i})
        if speaker == "agent":
            last_agent_msg = i

    if not pending:
        raise IngestError("no turn in this export had text and a timestamp, so nothing can be scored")

    # Turns must be in time order for the trace to load. Sort, and remember which
    # message each turn came from so tool calls still point at the right turn.
    pending.sort(key=lambda t: (t["start_ms"], t["_msg"]))
    turns = []
    msg_to_turn: dict[int, int] = {}
    for index, turn in enumerate(pending):
        msg_to_turn[turn.pop("_msg")] = index
        turns.append(turn)

    tool_calls = []
    for call in calls:
        after = call.pop("_after")
        tool_calls.append({"name": call["name"], "arguments": call["arguments"],
                           "turn": msg_to_turn.get(after) if after is not None else None})

    audio_url = artifact.get("stereoRecordingUrl") or artifact.get("recordingUrl") or artifact.get("recording")

    trace = {
        "call_id": str(data.get("id") or artifact.get("callId") or "vapi-call"),
        "agent": {"name": _agent_name(data), "platform": "vapi"},
        "turns": turns,
        "tool_calls": tool_calls,
        "expect": {},
    }
    call_date = _date_from(data.get("createdAt") or data.get("startedAt"))
    if call_date:
        trace["call_date"] = call_date

    notes = {
        "platform": "vapi",
        "call_id": trace["call_id"],
        "turns": len(turns),
        "tool_calls": len(tool_calls),
        "audio_url": audio_url if isinstance(audio_url, str) else None,
        "dropped": dropped,
        "warnings": warnings,
        "expectations": (
            "a Vapi export carries no expectations, so script, barge-in and latency are checked "
            "and tool arguments and required phrases are not; pass --expect with a JSON file to add them"
        ),
    }
    return trace, notes


def _agent_name(data: dict) -> str:
    assistant = data.get("assistant")
    if isinstance(assistant, dict):
        name = assistant.get("name")
        if isinstance(name, str) and name:
            return name
    return "vapi-agent"


def ingest(platform: str, data: dict) -> tuple[dict, dict]:
    """Map an export from `platform` onto a trace, with notes on what was left behind."""
    if platform == "vapi":
        return from_vapi(data)
    if platform == "retell":
        raise IngestError("the Retell adapter is next, not built yet; today only --from vapi works")
    raise IngestError(f"unknown platform {platform!r}; known: {', '.join(PLATFORMS)}")
