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


def test_retell_says_it_is_not_built_yet():
    with pytest.raises(IngestError) as exc:
        ingest("retell", {})
    assert "not built yet" in str(exc.value)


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
