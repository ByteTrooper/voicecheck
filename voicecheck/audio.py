"""Reading a call recording well enough to check the timings in a trace.

No dependencies: ``wave`` and ``array`` from the standard library, energy-based
speech detection. It is not a diariser and it cannot tell speakers apart. It is
good at one thing: finding when sound actually starts and stops, which is what a
platform's own latency numbers are usually wrong about.
"""
from __future__ import annotations

import array
import math
import sys
import wave
from pathlib import Path

FRAME_MS = 20


class AudioError(ValueError):
    pass


def read_wav_channels(path: str | Path) -> tuple[list[array.array], int]:
    """One sample array per channel, plus the sample rate.

    A stereo recording with one side per channel is the only recording where a
    barge-in can be measured exactly instead of inferred: the caller and the
    agent never share a channel, so overlap is a fact about the file.
    """
    p = Path(path)
    try:
        with wave.open(str(p), "rb") as w:
            if w.getsampwidth() != 2:
                raise AudioError(f"{p.name}: only 16-bit PCM is supported, got {8 * w.getsampwidth()}-bit")
            count, rate, n = w.getnchannels(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except wave.Error as exc:
        raise AudioError(f"{p.name}: not a readable WAV ({exc})") from exc
    interleaved = array.array("h")
    interleaved.frombytes(raw)
    if sys.byteorder == "big":
        interleaved.byteswap()
    if count == 1:
        return [interleaved], rate
    channels = [array.array("h", [0] * (len(interleaved) // count)) for _ in range(count)]
    for i in range(len(channels[0])):
        base = i * count
        for c in range(count):
            channels[c][i] = interleaved[base + c]
    return channels, rate


def read_wav(path: str | Path) -> tuple[array.array, int]:
    """Mono 16-bit samples and the sample rate. Multi-channel audio is averaged."""
    channels, rate = read_wav_channels(path)
    if len(channels) == 1:
        return channels[0], rate
    count = len(channels)
    mono = array.array("h", [0] * len(channels[0]))
    for i in range(len(mono)):
        mono[i] = int(sum(c[i] for c in channels) / count)
    return mono, rate


def frame_db(samples: array.array, rate: int, frame_ms: int = FRAME_MS) -> list[float]:
    """Per-frame loudness in dBFS. Silence is -120, not minus infinity, so maths works."""
    step = max(1, int(rate * frame_ms / 1000))
    out: list[float] = []
    for i in range(0, len(samples) - step + 1, step):
        total = 0
        for s in samples[i:i + step]:
            total += s * s
        rms = math.sqrt(total / step) / 32768.0
        out.append(20 * math.log10(rms) if rms > 0 else -120.0)
    return out


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return -120.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1)))))
    return ordered[k]


def speech_segments(samples: array.array, rate: int, frame_ms: int = FRAME_MS,
                    min_speech_ms: int = 150, min_gap_ms: int = 150) -> list[tuple[int, int]]:
    """(start_ms, end_ms) for each stretch of speech.

    The threshold is the noise floor plus 10 dB, kept inside a sane band, so a
    quiet recording and a noisy phone line both work without a tuning knob.
    """
    if not samples:
        return []
    dbs = frame_db(samples, rate, frame_ms)
    floor = _percentile(dbs, 20)
    threshold = min(max(floor + 10.0, -48.0), -28.0)
    voiced = [db > threshold for db in dbs]

    segments: list[list[int]] = []
    run_start = None
    for i, on in enumerate(voiced):
        if on and run_start is None:
            run_start = i
        elif not on and run_start is not None:
            segments.append([run_start, i])
            run_start = None
    if run_start is not None:
        segments.append([run_start, len(voiced)])

    merged: list[list[int]] = []
    for seg in segments:
        if merged and (seg[0] - merged[-1][1]) * frame_ms < min_gap_ms:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg)

    out = []
    for start, end in merged:
        start_ms, end_ms = start * frame_ms, end * frame_ms
        if end_ms - start_ms >= min_speech_ms:
            out.append((start_ms, end_ms))
    return out


def first_sound_after(segments: list[tuple[int, int]], at_ms: int, slack_ms: int = 80) -> int | None:
    """Start of the first speech segment that begins at or after ``at_ms``.

    A segment that is already running at ``at_ms`` is the caller's own speech, so
    it is skipped: the question is when the *next* voice starts, not when the
    current one is still going.
    """
    for start, end in segments:
        if start >= at_ms - slack_ms:
            return start
    return None


def speech_ms(segments: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in segments)
