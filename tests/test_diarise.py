"""The two-speaker split, on recordings whose answer we already know.

The audio here is synthetic on purpose: two harmonic stacks with different
fundamentals and different brightness, placed on a known timeline, so the test
can assert the exact overlap rather than trust a recording's own claim. The
worked example in examples/sarvam-loop is the real-audio check.
"""
import array
import math
import wave
from pathlib import Path

from voicecheck import checks, diarise
from voicecheck import trace as trace_mod

RATE = 16000


def _voice(samples: array.array, start_ms: int, end_ms: int, f0: float, harmonics: int,
           amplitude: float) -> None:
    start = int(start_ms * RATE / 1000)
    end = min(len(samples), int(end_ms * RATE / 1000))
    for n in range(start, end):
        t = n / RATE
        value = 0.0
        for k in range(1, harmonics + 1):
            value += math.sin(2 * math.pi * f0 * k * t) / k
        samples[n] = int(max(-32000, min(32000, samples[n] + value * amplitude)))


def _wav(path: Path, segments: list[tuple[int, int, str]], total_ms: int) -> Path:
    samples = array.array("h", [0] * int(total_ms * RATE / 1000))
    for n in range(len(samples)):
        samples[n] = 20 if n % 7 else -20          # a little line noise
    for start, end, who in segments:
        if who == "caller":
            _voice(samples, start, end, 118.0, 5, 7000)     # darker
        else:
            _voice(samples, start, end, 223.0, 11, 6000)    # brighter
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    return path


def _stereo_wav(path: Path, left: list[tuple[int, int, str]], right: list[tuple[int, int, str]],
                total_ms: int) -> Path:
    """One side per channel: the caller on the left, the agent on the right."""
    left_ch = array.array("h", [0] * int(total_ms * RATE / 1000))
    right_ch = array.array("h", [0] * int(total_ms * RATE / 1000))
    for start, end, who in left:
        _voice(left_ch, start, end, 118.0, 5, 7000)
    for start, end, who in right:
        _voice(right_ch, start, end, 118.0, 5, 7000)      # same voice on purpose
    interleaved = array.array("h", [0] * (len(left_ch) * 2))
    for i in range(len(left_ch)):
        interleaved[2 * i] = left_ch[i]
        interleaved[2 * i + 1] = right_ch[i]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(interleaved.tobytes())
    return path


def _trace(turns, audio=None, expect=None):
    data = {"call_id": "diarise-case", "turns": turns}
    if audio:
        data["audio"] = str(audio)
    if expect:
        data["expect"] = expect
    return trace_mod.parse(data, path=Path(".") if audio else None)


def turn(speaker, text, start, end):
    return {"speaker": speaker, "text": text, "start_ms": start, "end_ms": end}


# --- the split itself -------------------------------------------------------


def test_alternating_turns_split_cleanly_with_no_overlap(tmp_path):
    audio = _wav(tmp_path / "alt.wav",
                 [(0, 1000, "caller"), (1300, 2300, "agent")], 3000)
    t = _trace([turn("caller", "नमस्ते", 0, 1000), turn("agent", "जी बोलिए", 1300, 2300)], audio)
    d = diarise.diarise(t)
    assert d.available, d.reason
    assert d.overlaps == []
    assert abs(d.caller_ms - 1000) < 200
    assert abs(d.agent_ms - 1000) < 200


def test_a_caller_talking_over_the_agent_is_measured(tmp_path):
    audio = _wav(tmp_path / "overlap.wav",
                 [(0, 1000, "caller"), (1300, 3000, "agent"), (2000, 2400, "caller")], 3200)
    t = _trace([turn("caller", "मेरा अपॉइंटमेंट है", 0, 1000),
                turn("agent", "जी, परसों का स्लॉट देखता हूँ", 1300, 3000)], audio)
    d = diarise.diarise(t)
    assert d.available, d.reason
    assert len(d.overlaps) == 1, d.overlaps
    overlap = d.overlaps[0]
    assert abs(overlap["ms"] - 400) < 120, overlap
    assert overlap["agent_after_caller_ms"] > 300


def test_two_speakers_with_no_solo_speech_is_refused_not_guessed(tmp_path):
    audio = _wav(tmp_path / "mixed.wav", [(0, 2000, "caller"), (0, 2000, "agent")], 2000)
    t = _trace([turn("caller", "हैलो", 0, 2000), turn("agent", "जी बोलिए", 0, 2000)], audio)
    d = diarise.diarise(t)
    assert not d.available
    assert "solo speech" in d.reason


# --- what the check does with it -------------------------------------------


def test_barge_in_reports_a_number_from_the_recording(tmp_path):
    audio = _wav(tmp_path / "overlap2.wav",
                 [(0, 1000, "caller"), (1300, 3000, "agent"), (2000, 2400, "caller")], 3200)
    t = _trace([turn("caller", "मेरा अपॉइंटमेंट है", 0, 1000),
                turn("agent", "जी, परसों का स्लॉट देखता हूँ", 1300, 3000)], audio)
    d = diarise.diarise(t)
    found = checks.check_barge_in(t, checks.DEFAULTS, d)
    measured = [f for f in found if "measured_overlap_ms" in f.evidence]
    assert measured, [f.message for f in found]
    assert any("both voices at once" in f.message for f in measured)


def test_timings_that_deny_an_overlap_the_recording_has_are_flagged(tmp_path):
    audio = _wav(tmp_path / "overlap3.wav",
                 [(0, 1000, "caller"), (1300, 3000, "agent"), (2000, 2400, "caller")], 3200)
    t = _trace([turn("caller", "मेरा अपॉइंटमेंट है", 0, 1000),
                turn("agent", "जी, परसों का स्लॉट देखता हूँ", 1300, 3000)], audio)
    report = checks.evaluate(t)
    assert report["diarisation"]["available"] is True
    assert report["checks"]["barge_in"]["status"] in {"fail", "warn"}
    assert any("the timings are wrong" in f["message"]
               for f in report["checks"]["barge_in"]["findings"])


def test_a_recording_that_cannot_be_split_says_so_instead_of_passing_quietly(tmp_path):
    audio = _wav(tmp_path / "mixed2.wav", [(0, 2000, "caller"), (0, 2000, "agent")], 2000)
    t = _trace([turn("caller", "हैलो", 0, 2000), turn("agent", "जी बोलिए", 0, 2000)], audio)
    report = checks.evaluate(t)
    assert report["diarisation"]["available"] is False
    assert any(f["status"] == "skip" and "could not be measured" in f["message"]
               for f in report["checks"]["barge_in"]["findings"])


def test_a_trace_without_audio_keeps_the_old_behaviour():
    t = _trace([turn("caller", "हैलो", 0, 1000), turn("agent", "जी, बोलिए।", 1500, 2500)])
    report = checks.evaluate(t)
    assert report["diarisation"]["available"] is False
    assert report["checks"]["barge_in"]["status"] == "pass"
    assert not any("could not be measured" in f["message"]
                   for f in report["checks"]["barge_in"]["findings"])


# --- the case that needs no speaker model at all ----------------------------


def test_a_two_channel_recording_measures_the_overlap_exactly(tmp_path):
    audio = _stereo_wav(tmp_path / "stereo.wav",
                        left=[(0, 1000, "caller"), (2000, 2400, "caller")],
                        right=[(1200, 3000, "agent")], total_ms=3200)
    t = _trace([turn("caller", "मेरा अपॉइंटमेंट है", 0, 1000),
                turn("agent", "जी, परसों का स्लॉट देखता हूँ", 1200, 3000),
                turn("caller", "नहीं, रुकिए", 2000, 2400)], audio)
    d = diarise.diarise(t)
    assert d.available, d.reason
    assert "two-channel" in d.method
    assert len(d.overlaps) == 1, d.overlaps
    assert abs(d.overlaps[0]["ms"] - 400) <= 40
    assert d.overlaps[0]["agent_after_caller_ms"] > 900


def test_the_two_channel_path_does_not_need_the_voices_to_differ(tmp_path):
    # both channels carry the same synthetic voice: the mono split would refuse,
    # the two-channel split does not care
    audio = _stereo_wav(tmp_path / "stereo2.wav",
                        left=[(0, 1000, "caller"), (2500, 3000, "caller")],
                        right=[(1200, 3200, "agent")], total_ms=3400)
    t = _trace([turn("caller", "हैलो", 0, 1000),
                turn("agent", "जी बोलिए", 1200, 3200),
                turn("caller", "रुकिए", 2500, 3000)], audio)
    d = diarise.diarise(t)
    assert d.available, d.reason
    assert d.overlaps and abs(d.overlaps[0]["ms"] - 500) <= 40
