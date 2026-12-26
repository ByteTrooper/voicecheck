"""Streaming latency: the first word the caller hears, stage by stage.

A batch cascade's number is the sum of its stages; a streaming pipeline's is the
first token of each. These tests pin both, and pin the difference between the
number a pipeline logs and the number a recording shows.
"""
import array
import math
import wave
from pathlib import Path

import pytest

from voicecheck import checks
from voicecheck import trace as trace_mod


def turn(speaker, text, start, end, stream=None):
    data = {"speaker": speaker, "text": text, "start_ms": start, "end_ms": end}
    if stream is not None:
        data["stream"] = stream
    return data


def mk(turns, expect=None, audio=None):
    data = {"call_id": "stream-case", "turns": turns}
    if expect is not None:
        data["expect"] = expect
    if audio:
        data["audio"] = str(audio)
    return trace_mod.parse(data)


def _tone_wav(path: Path, bursts: list[tuple[int, int]], total_ms: int, rate: int = 16000) -> Path:
    samples = array.array("h", [0] * int(total_ms * rate / 1000))
    for start_ms, end_ms in bursts:
        for n in range(int(start_ms * rate / 1000), min(len(samples), int(end_ms * rate / 1000))):
            samples[n] = int(6000 * math.sin(2 * math.pi * 180 * n / rate))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return path


STREAMED = {"caller_end_ms": 2000, "stt_final_ms": 2180, "llm_first_token_ms": 2340,
            "tts_first_audio_ms": 2560}


def test_a_streamed_reply_reports_its_first_word_and_each_stage():
    t = mk([turn("caller", "कल का स्लॉट है क्या", 0, 2000),
            turn("agent", "जी हाँ।", 2560, 3400, stream=STREAMED)])
    found = checks.check_latency(t, checks.DEFAULTS)
    streamed = [f for f in found if f.evidence.get("streaming")]
    assert streamed, [f.message for f in found]
    assert streamed[0].status == "pass"
    assert "p50 560 ms" in streamed[0].message
    assert "stt 180 ms" in streamed[0].message
    assert "model ttft 160 ms" in streamed[0].message
    assert "tts ttfb 220 ms" in streamed[0].message


def test_a_slow_streaming_pipeline_fails_against_its_own_limit():
    slow = {"caller_end_ms": 2000, "stt_final_ms": 2400, "llm_first_token_ms": 2900,
            "tts_first_audio_ms": 3200}
    t = mk([turn("caller", "कल का स्लॉट है क्या", 0, 2000),
            turn("agent", "जी हाँ।", 3200, 4000, stream=slow)])
    found = checks.check_latency(t, checks.DEFAULTS)
    streamed = [f for f in found if f.evidence.get("streaming")]
    assert streamed[0].status == "fail"
    assert "1200 ms" in streamed[0].message and "400 ms over" in streamed[0].message


def test_a_case_can_set_its_own_streaming_limit():
    t = mk([turn("caller", "कल का स्लॉट है क्या", 0, 2000),
            turn("agent", "जी हाँ।", 2560, 3400, stream=STREAMED)],
           expect={"stream_max_response_ms": 400})
    found = checks.check_latency(t, checks.DEFAULTS)
    streamed = [f for f in found if f.evidence.get("streaming")]
    assert streamed[0].status == "fail"


def test_a_trace_that_mixes_streamed_and_batch_replies_says_so():
    t = mk([turn("caller", "एक", 0, 1000), turn("agent", "जी।", 1500, 2000, stream=STREAMED),
            turn("caller", "दो", 2500, 3500), turn("agent", "जी।", 4000, 4500)])
    found = checks.check_latency(t, checks.DEFAULTS)
    assert any(f.status == "warn" and "no stage events" in f.message for f in found)


def test_an_unknown_stage_event_is_rejected():
    with pytest.raises(trace_mod.TraceError):
        mk([turn("caller", "एक", 0, 1000),
            turn("agent", "जी।", 1500, 2000, stream={"vad_end_ms": 1400})])


def test_the_recording_says_how_long_the_caller_actually_waited(tmp_path):
    # the trace claims the agent started 200 ms after the caller; the audio has it at 500 ms
    audio = _tone_wav(tmp_path / "late.wav", [(0, 1000), (1500, 2500)], 3000)
    t = mk([turn("caller", "कल का स्लॉट है क्या", 0, 1000),
            turn("agent", "जी हाँ।", 1200, 2500)], audio=audio)
    # the recording is read by evaluate(), which is what passes the speech segments in
    report = checks.evaluate(t)
    findings = report["checks"]["latency"]["findings"]
    assert any(f["status"] == "warn" and "the caller hears silence for" in f["message"]
               for f in findings)
    felt = [f for f in findings if "audio_p50_ms" in f.get("evidence", {})]
    assert felt and felt[0]["evidence"]["audio_p50_ms"] > felt[0]["evidence"]["logged_p50_ms"]


def test_a_batch_number_and_a_streaming_number_are_not_the_same_thing():
    batch = mk([turn("caller", "कल का स्लॉट है क्या", 0, 2000),
                turn("agent", "जी हाँ।", 3151, 4000)])
    streamed = mk([turn("caller", "कल का स्लॉट है क्या", 0, 2000),
                   turn("agent", "जी हाँ।", 2560, 3400, stream=STREAMED)])
    batch_found = checks.check_latency(batch, checks.DEFAULTS)
    stream_found = checks.check_latency(streamed, checks.DEFAULTS)
    assert not any(f.evidence.get("streaming") for f in batch_found)
    assert any(f.evidence.get("streaming") for f in stream_found)
