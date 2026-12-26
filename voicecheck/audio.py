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


def read_wav(path: str | Path) -> tuple[array.array, int]:
    """Mono 16-bit samples and the sample rate. Multi-channel audio is averaged."""
    p = Path(path)
    try:
        with wave.open(str(p), "rb") as w:
            if w.getsampwidth() != 2:
                raise AudioError(f"{p.name}: only 16-bit PCM is supported, got {8 * w.getsampwidth()}-bit")
            channels, rate, n = w.getnchannels(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except wave.Error as exc:
        raise AudioError(f"{p.name}: not a readable WAV ({exc})") from exc
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    if channels > 1:
        mono = array.array("h", [0] * (len(samples) // channels))
        for i in range(len(mono)):
            base = i * channels
            mono[i] = int(sum(samples[base:base + channels]) / channels)
        samples = mono
    return samples, rate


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
    """Start of the first speech segment that begins at or after ``at_ms``."""
    for start, end in segments:
        if end >= at_ms - slack_ms:
            return max(start, at_ms - slack_ms)
    return None


def speech_ms(segments: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in segments)
