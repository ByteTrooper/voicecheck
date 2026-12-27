import json

import pytest

from voicecheck.ingest import IngestError, from_vapi, ingest


def vapi_call(**overrides):
    call = {
        "id": "vapi-call-001",
        "createdAt": "2026-12-20T09:15:00.000Z",
        "assistant": {"name": "appointment-agent"},
        "artifact": {
            "stereoRecordingUrl": "https://example.invalid/stereo.wav",
            "recordingUrl": "https://example.invalid/mono.wav",
            "messages": [
                {"role": "bot", "message": "नमस्ते", "secondsFromStart": 0.5, "duration": 2.1},
                {"role": "user", "message": "मेरा पिन कोड पाँच छह शून्य शून्य तीन चार है",
                 "secondsFromStart": 7.2, "duration": 4.5},
                {"role": "tool_calls", "secondsFromStart": 12.0,
                 "toolCalls": [{"function": {"name": "update_pincode",
                                             "arguments": "{\"pincode\": \"५६००३४\"}"}}]},
                {"role": "tool_call_result", "secondsFromStart": 12.4, "result": "ok"},
                {"role": "bot", "message": "ठीक है", "secondsFromStart": 15.0, "duration": 1.4},
            ],
        },
    }
    call.update(overrides)
    return call


def test_roles_timings_and_duration():
    trace, notes = from_vapi(vapi_call())
    assert [t["speaker"] for t in trace["turns"]] == ["agent", "caller", "agent"]
    assert trace["turns"][0]["start_ms"] == 500
    assert trace["turns"][0]["end_ms"] == 2600
    assert notes["turns"] == 3


def test_tool_arguments_arrive_as_a_json_string():
    trace, notes = from_vapi(vapi_call())
    assert notes["tool_calls"] == 1
    call = trace["tool_calls"][0]
    assert call["name"] == "update_pincode"
    assert call["arguments"] == {"pincode": "५६००३४"}
    assert call["turn"] == 0  # the agent turn that asked for it


def test_tool_result_is_dropped_with_a_reason():
    _trace, notes = from_vapi(vapi_call())
    assert any("tool result" in line for line in notes["dropped"])


def test_the_recording_is_reported_as_a_url_not_invented_as_a_file():
    trace, notes = from_vapi(vapi_call())
    assert "audio" not in trace
    assert notes["audio_url"] == "https://example.invalid/stereo.wav"


def test_a_call_without_messages_is_refused():
    with pytest.raises(IngestError) as exc:
        from_vapi({"id": "x", "artifact": {}})
    assert "artifact.messages" in str(exc.value)


def test_messages_out_of_order_are_sorted_by_time():
    call = vapi_call()
    msgs = call["artifact"]["messages"]
    call["artifact"]["messages"] = [msgs[1], msgs[0], msgs[4]]
    trace, _notes = from_vapi(call)
    starts = [t["start_ms"] for t in trace["turns"]]
    assert starts == sorted(starts)


def test_a_message_without_a_timestamp_is_dropped_not_placed_at_zero():
    call = vapi_call()
    call["artifact"]["messages"].append({"role": "user", "message": "hello"})
    trace, notes = from_vapi(call)
    assert len(trace["turns"]) == 3
    assert any("no timestamp" in line for line in notes["dropped"])


def test_arguments_that_are_not_json_are_kept_raw_with_a_warning():
    call = vapi_call()
    call["artifact"]["messages"][2]["toolCalls"][0]["function"]["arguments"] = "pincode=560034"
    trace, notes = from_vapi(call)
    assert trace["tool_calls"][0]["arguments"] == {"raw": "pincode=560034"}
    assert any("not a JSON object" in line for line in notes["warnings"])


def test_call_date_comes_from_created_at():
    trace, _notes = from_vapi(vapi_call())
    assert trace["call_date"] == "2026-12-20"


def test_expectations_are_declared_missing():
    _trace, notes = from_vapi(vapi_call())
    assert "no expectations" in notes["expectations"]


def retell_call(**overrides):
    call = {
        "call_id": "retell-call-001",
        "agent_name": "appointment-agent",
        "start_timestamp": 1766232000000,
        "duration_ms": 21000,
        "recording_url": "https://example.invalid/retell.wav",
        "transcript_with_tool_calls": [
            {"role": "agent", "content": "नमस्ते", "words": [
                {"word": "नमस्ते", "start": 0.5, "end": 1.1}]},
            {"role": "user", "content": "मेरा पिन कोड पाँच छह शून्य शून्य तीन चार है", "words": [
                {"word": "मेरा", "start": 2.0, "end": 2.4},
                {"word": "है", "start": 6.0, "end": 6.3}]},
            {"role": "agent", "content": "ठीक है", "words": [
                {"word": "ठीक", "start": 7.5, "end": 8.0}],
             "tool_calls": [{"name": "update_pincode",
                             "arguments": {"pincode": "560034"}}]},
        ],
    }
    call.update(overrides)
    return call


def test_retell_word_timings_become_turn_timings():
    trace, notes = ingest("retell", retell_call())
    assert [t["speaker"] for t in trace["turns"]] == ["agent", "caller", "agent"]
    assert trace["turns"][1]["start_ms"] == 2000
    assert trace["turns"][1]["end_ms"] == 6300
    assert notes["turns"] == 3


def test_retell_does_not_invent_an_interruption_flag():
    # Retell's documented call object has no per-turn interruption field, so an
    # export that happens to carry one must not turn into evidence for barge-in.
    call = retell_call()
    call["transcript_with_tool_calls"][2]["metadata"] = {"interrupted": True}
    trace, _notes = ingest("retell", call)
    assert "interrupted" not in trace["turns"][2]


def test_retell_tool_calls_attach_to_the_agent_turn_before_them():
    trace, notes = ingest("retell", retell_call())
    assert notes["tool_calls"] == 1
    assert trace["tool_calls"][0] == {"name": "update_pincode",
                                      "arguments": {"pincode": "560034"}, "turn": 0}


def test_retell_tool_call_in_the_flat_shape_is_read():
    call = retell_call()
    call["transcript_with_tool_calls"][2].pop("tool_calls")
    call["transcript_with_tool_calls"][2]["tool_name"] = "update_pincode"
    call["transcript_with_tool_calls"][2]["arguments"] = "{\"pincode\": \"560034\"}"
    trace, _notes = ingest("retell", call)
    assert trace["tool_calls"][0]["arguments"] == {"pincode": "560034"}


def test_retell_entry_without_word_timings_is_dropped():
    call = retell_call()
    call["transcript_with_tool_calls"].append({"role": "user", "content": "hello"})
    trace, notes = ingest("retell", call)
    assert len(trace["turns"]) == 3
    assert any("no word timings" in line for line in notes["dropped"])


def test_retell_recording_is_reported_as_a_url():
    trace, notes = ingest("retell", retell_call())
    assert "audio" not in trace
    assert notes["audio_url"] == "https://example.invalid/retell.wav"


def test_retell_without_a_transcript_is_refused():
    with pytest.raises(IngestError) as exc:
        ingest("retell", {"call_id": "x"})
    assert "transcript_object" in str(exc.value)


def test_retell_trace_loads_and_scores(tmp_path):
    from voicecheck import checks, trace as trace_mod

    trace, _notes = ingest("retell", retell_call())
    path = tmp_path / "retell-call-001.json"
    path.write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
    report = checks.evaluate(trace_mod.load(path))
    assert report["call_id"] == "retell-call-001"
    assert "script" in report["checks"]


def test_unknown_platform_is_named():
    with pytest.raises(IngestError) as exc:
        ingest("twilio", {})
    assert "unknown platform" in str(exc.value)


def test_the_ingested_trace_loads_and_scores(tmp_path):
    from voicecheck import checks, trace as trace_mod

    trace, _notes = from_vapi(vapi_call())
    path = tmp_path / "vapi-call-001.json"
    path.write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
    loaded = trace_mod.load(path)
    report = checks.evaluate(loaded)
    assert report["call_id"] == "vapi-call-001"
    assert "script" in report["checks"]
