"""Who is speaking in a mono recording, as far as three bands can tell.

A trace already says when each turn starts and ends, so the speakers do not have
to be discovered from nothing: a frame inside a turn where nobody else is talking
is labelled by construction, and those frames teach a spectral profile per
speaker. Every speech frame is then read as a mixture of those two profiles, and
the frames that are a mixture of both are the overlaps a turn-timing-only check
cannot see.

Three one-pole filters split each frame into low, mid and high energy; a frame
is the proportions between them. Two profiles A and B define a line segment, and
a frame projects onto it: at A only the caller is talking, at B only the agent,
in between both are. No model, no network, no dependencies, one pass over the
samples.

What it is not: a speaker recogniser. It cannot name voices, it needs about half
a second of solo speech from each side to learn from, and it refuses to split two
voices whose profiles are too close to tell apart rather than guessing. What it
can do is answer the question barge-in actually asks - did both people make
sound at the same moment, and for how long.
"""
from __future__ import annotations

import array
import math
from dataclasses import dataclass, field

from . import audio as audio_mod
from .trace import Trace

FRAME_MS = 20
MIN_SOLO_FRAMES = 25        # 0.5 s of solo speech before a profile is trusted
MIN_ACTIVE_FRAMES = 3       # 60 ms of sound before a speaker counts as active
MERGE_GAP_FRAMES = 5        # 100 ms of silence does not end an utterance
EDGE_MARGIN_MS = 60         # ignore frames this close to a turn boundary
MIN_SHARE = 0.25            # a speaker is present at 25% of the frame's energy
MAX_RESIDUAL = 0.18         # further off the caller-agent line than this is neither
MIN_SEPARATION = 0.02       # profiles closer than this cannot be told apart
MIN_HELD_OUT_ACCURACY = 0.85  # how well the profiles must place speech they did not see
MIN_OVERLAP_MS = 120        # shorter than this is a frame straddling a boundary, not a barge-in


@dataclass
class Frame:
    index: int
    start_ms: int
    db: float
    bands: tuple[float, float, float]      # low, mid, high energy proportions
    caller_share: float = 0.0
    agent_share: float = 0.0
    speech: bool = False
    label: str | None = None               # "caller", "agent", "both" or None


@dataclass
class Diarisation:
    available: bool
    reason: str = ""
    method: str = "three-band energy, frame projected onto the caller-agent profile line"
    caller_ms: int = 0
    agent_ms: int = 0
    both_ms: int = 0
    speech_ms: int = 0
    separation: float = 0.0
    accuracy: float = 0.0
    overlaps: list[dict] = field(default_factory=list)
    frames: int = 0

    @property
    def overlap_ms(self) -> int:
        return sum(o["ms"] for o in self.overlaps)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return -120.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1)))))
    return ordered[k]


def _frame_bands(samples: array.array, rate: int, frame_ms: int = FRAME_MS) -> list[Frame]:
    """One pass: three one-pole filters, per-frame energy in each band."""
    step = max(1, int(rate * frame_ms / 1000))
    a_low = 1.0 - math.exp(-2.0 * math.pi * 300.0 / rate)
    a_mid = 1.0 - math.exp(-2.0 * math.pi * 1200.0 / rate)
    lp_low = 0.0
    lp_mid = 0.0
    frames: list[Frame] = []
    acc = [0.0, 0.0, 0.0]
    n = 0
    for s in samples:
        x = s / 32768.0
        lp_low += a_low * (x - lp_low)
        lp_mid += a_mid * (x - lp_mid)
        low = lp_low
        mid = lp_mid - lp_low
        high = x - lp_mid
        acc[0] += low * low
        acc[1] += mid * mid
        acc[2] += high * high
        n += 1
        if n == step:
            total = acc[0] + acc[1] + acc[2]
            db = 10.0 * math.log10(total / n) if total > 0 else -120.0
            bands = (acc[0] / total, acc[1] / total, acc[2] / total) if total > 0 else (1 / 3, 1 / 3, 1 / 3)
            frames.append(Frame(index=len(frames), start_ms=len(frames) * frame_ms,
                                db=db, bands=bands))
            acc = [0.0, 0.0, 0.0]
            n = 0
    return frames


def _solo_masks(trace: Trace, frames: list[Frame]) -> tuple[set[int], set[int]]:
    """Frame indexes where exactly one speaker is talking, by the trace's own timings."""
    caller_only: set[int] = set()
    agent_only: set[int] = set()
    for f in frames:
        t = f.start_ms
        in_caller = any(c.start_ms + EDGE_MARGIN_MS <= t <= c.end_ms - EDGE_MARGIN_MS
                        for c in trace.caller_turns)
        in_agent = any(a.start_ms + EDGE_MARGIN_MS <= t <= a.end_ms - EDGE_MARGIN_MS
                       for a in trace.agent_turns)
        covered_by_agent = any(a.start_ms <= t <= a.end_ms for a in trace.agent_turns)
        covered_by_caller = any(c.start_ms <= t <= c.end_ms for c in trace.caller_turns)
        if in_caller and not covered_by_agent:
            caller_only.add(f.index)
        elif in_agent and not covered_by_caller:
            agent_only.add(f.index)
    return caller_only, agent_only


def _project(frame: Frame, caller_profile, agent_profile) -> tuple[float, float, float]:
    """Where a frame sits between the two profiles: (caller share, agent share, residual)."""
    axis = tuple(agent_profile[i] - caller_profile[i] for i in range(3))
    separation_sq = sum(a * a for a in axis)
    if separation_sq <= 0:
        return 0.5, 0.5, 1.0
    rel = tuple(frame.bands[i] - caller_profile[i] for i in range(3))
    t = sum(rel[i] * axis[i] for i in range(3)) / separation_sq
    t = max(0.0, min(1.0, t))
    projected = tuple(caller_profile[i] + t * axis[i] for i in range(3))
    residual = math.sqrt(sum((frame.bands[i] - projected[i]) ** 2 for i in range(3)))
    return 1.0 - t, t, residual


def _held_out_accuracy(frames: list[Frame], caller_only: set[int], agent_only: set[int]) -> float:
    """How often the profiles place solo speech they were not built from.

    This is the honesty check. Two people who sound alike still produce two
    profiles, and a split that scores near chance on its own held-out speech is
    not a measurement; it is a coin flip with a decimal point.
    """
    by_index = {f.index: f for f in frames}
    caller_ids = sorted(i for i in caller_only if i in by_index)
    agent_ids = sorted(i for i in agent_only if i in by_index)
    if len(caller_ids) < 2 or len(agent_ids) < 2:
        return 0.0

    def split(ids: list[int]) -> tuple[list[int], list[int]]:
        return ids[0::2], ids[1::2]

    caller_a, caller_b = split(caller_ids)
    agent_a, agent_b = split(agent_ids)
    if not (caller_a and caller_b and agent_a and agent_b):
        return 0.0

    total = correct = 0
    for train_caller, train_agent, test_caller, test_agent in (
            (caller_a, agent_a, caller_b, agent_b),
            (caller_b, agent_b, caller_a, agent_a)):
        cp = _mean_bands([by_index[i] for i in train_caller])
        ap = _mean_bands([by_index[i] for i in train_agent])
        for i in test_caller:
            caller_share, agent_share, residual = _project(by_index[i], cp, ap)
            if residual <= MAX_RESIDUAL:
                total += 1
                correct += 1 if caller_share >= 0.5 else 0
        for i in test_agent:
            caller_share, agent_share, residual = _project(by_index[i], cp, ap)
            if residual <= MAX_RESIDUAL:
                total += 1
                correct += 1 if agent_share >= 0.5 else 0
    return correct / total if total else 0.0


def _runs(active: list[bool], min_len: int, merge_gap: int) -> list[tuple[int, int]]:
    """(start, end) frame indexes of activity, short gaps merged and short runs dropped."""
    runs: list[list[int]] = []
    start = None
    for i, on in enumerate(active):
        if on and start is None:
            start = i
        elif not on and start is not None:
            runs.append([start, i])
            start = None
    if start is not None:
        runs.append([start, len(active)])

    merged: list[list[int]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = run[1]
        else:
            merged.append(run)
    return [(a, b) for a, b in merged if b - a >= min_len]


def _mean_bands(frames: list[Frame]) -> tuple[float, float, float]:
    return tuple(sum(f.bands[i] for f in frames) / len(frames) for i in range(3))


def _channel_runs(channel: array.array, rate: int, frame_ms: int) -> list[tuple[int, int]]:
    """Speech runs on one channel, from that channel's own energy."""
    dbs = audio_mod.frame_db(channel, rate, frame_ms)
    if not dbs:
        return []
    threshold = min(max(_percentile(dbs, 20) + 10.0, -48.0), -28.0)
    return _runs([db > threshold for db in dbs], MIN_ACTIVE_FRAMES, MERGE_GAP_FRAMES)


def _from_channels(trace: Trace, channels: list[array.array], rate: int,
                   frame_ms: int) -> Diarisation:
    """A recording with one side per channel: overlap is a fact, not an inference."""
    mapping = {"caller": 0, "agent": 1}
    raw_mapping = trace.expect.get("channels") if isinstance(trace.expect, dict) else None
    if isinstance(raw_mapping, dict):
        mapping.update({k: v for k, v in raw_mapping.items() if k in mapping})
    for who, index in mapping.items():
        if not isinstance(index, int) or not 0 <= index < len(channels):
            return Diarisation(False, f"expect.channels names channel {index!r} for the {who}, "
                                      f"but the recording has {len(channels)}")

    caller_runs = _channel_runs(channels[mapping["caller"]], rate, frame_ms)
    agent_runs = _channel_runs(channels[mapping["agent"]], rate, frame_ms)
    if not caller_runs or not agent_runs:
        return Diarisation(False, "one of the two channels has no speech in it")

    overlaps: list[dict] = []
    for c0, c1 in caller_runs:
        for a0, a1 in agent_runs:
            start, end = max(c0, a0), min(c1, a1)
            if (end - start) * frame_ms < MIN_OVERLAP_MS:
                continue
            overlaps.append({
                "start_ms": start * frame_ms,
                "end_ms": end * frame_ms,
                "ms": (end - start) * frame_ms,
                "agent_after_caller_ms": max(0, (a1 - start) * frame_ms),
            })
    overlaps.sort(key=lambda o: o["start_ms"])

    frames = max(len(channels[mapping["caller"]]), len(channels[mapping["agent"]])) // max(
        1, int(rate * frame_ms / 1000))
    return Diarisation(
        available=True,
        method=(f"two-channel recording, caller on channel {mapping['caller']} and agent on "
                f"channel {mapping['agent']}: overlap measured per channel, no speaker model"),
        caller_ms=sum(b - a for a, b in caller_runs) * frame_ms,
        agent_ms=sum(b - a for a, b in agent_runs) * frame_ms,
        both_ms=sum(o["ms"] for o in overlaps),
        speech_ms=(sum(b - a for a, b in caller_runs) + sum(b - a for a, b in agent_runs)) * frame_ms,
        accuracy=1.0,
        overlaps=overlaps,
        frames=frames,
    )


def diarise(trace: Trace, samples: array.array | None = None, rate: int = 16000,
            channels: list[array.array] | None = None,
            frame_ms: int = FRAME_MS) -> Diarisation:
    """Split the recording into caller, agent, and both at once.

    A two-channel recording is measured per channel, which is exact. A mono one
    is split by spectral profile, which is a best effort with a self-check that
    refuses when the two sides sound too alike to tell apart.
    """
    if channels is not None and len(channels) >= 2:
        return _from_channels(trace, channels, rate, frame_ms)
    if samples is None:
        if not trace.audio:
            return Diarisation(False, "this trace has no recording")
        try:
            channels, rate = audio_mod.read_wav_channels(trace.audio)
        except audio_mod.AudioError as exc:
            return Diarisation(False, f"the recording could not be read: {exc}")
        if len(channels) >= 2:
            return _from_channels(trace, channels, rate, frame_ms)
        samples = channels[0]

    frames = _frame_bands(samples, rate, frame_ms)
    if not frames:
        return Diarisation(False, "the recording is too short to frame")

    threshold = min(max(_percentile([f.db for f in frames], 20) + 10.0, -48.0), -28.0)
    for f in frames:
        f.speech = f.db > threshold
    speech = [f for f in frames if f.speech]
    if len(speech) < 2 * MIN_SOLO_FRAMES:
        return Diarisation(False, "not enough speech in the recording to split", frames=len(frames))

    caller_only, agent_only = _solo_masks(trace, speech)
    if len(caller_only) < MIN_SOLO_FRAMES or len(agent_only) < MIN_SOLO_FRAMES:
        return Diarisation(
            False,
            f"needs {MIN_SOLO_FRAMES * frame_ms} ms of solo speech per speaker to learn from, "
            f"got {len(caller_only) * frame_ms} ms caller and {len(agent_only) * frame_ms} ms agent",
            frames=len(frames))

    accuracy = _held_out_accuracy(speech, caller_only, agent_only)
    if accuracy < MIN_HELD_OUT_ACCURACY:
        return Diarisation(
            False,
            f"the two sides of this call cannot be told apart from the recording: the profiles "
            f"place only {accuracy:.0%} of their own held-out speech on the right speaker "
            f"(needs {MIN_HELD_OUT_ACCURACY:.0%}); the same voice is often used for both sides",
            accuracy=accuracy, frames=len(frames))

    by_index = {f.index: f for f in speech}
    caller_profile = _mean_bands([by_index[i] for i in caller_only if i in by_index])
    agent_profile = _mean_bands([by_index[i] for i in agent_only if i in by_index])

    axis = tuple(agent_profile[i] - caller_profile[i] for i in range(3))
    separation = math.sqrt(sum(a * a for a in axis))
    if separation < MIN_SEPARATION:
        return Diarisation(
            False,
            "the two voices have the same spectral shape in this recording, so they cannot be "
            "told apart from three bands; use per-turn audio or a platform that logs speakers",
            separation=separation, frames=len(frames))

    for f in speech:
        caller_share, agent_share, residual = _project(f, caller_profile, agent_profile)
        if residual > MAX_RESIDUAL:
            continue
        f.agent_share = agent_share
        f.caller_share = caller_share
        caller_here = f.caller_share >= MIN_SHARE
        agent_here = f.agent_share >= MIN_SHARE
        f.label = "both" if caller_here and agent_here else ("caller" if caller_here else
                                                            ("agent" if agent_here else None))

    caller_active = [f.label in {"caller", "both"} for f in frames]
    agent_active = [f.label in {"agent", "both"} for f in frames]
    both_active = [f.label == "both" for f in frames]

    caller_runs = _runs(caller_active, MIN_ACTIVE_FRAMES, MERGE_GAP_FRAMES)
    agent_runs = _runs(agent_active, MIN_ACTIVE_FRAMES, MERGE_GAP_FRAMES)

    overlaps: list[dict] = []
    for c0, c1 in caller_runs:
        for a0, a1 in agent_runs:
            start, end = max(c0, a0), min(c1, a1)
            if (end - start) * frame_ms < MIN_OVERLAP_MS:
                continue
            overlaps.append({
                "start_ms": start * frame_ms,
                "end_ms": end * frame_ms,
                "ms": (end - start) * frame_ms,
                # how long the agent kept making sound after the caller cut in
                "agent_after_caller_ms": max(0, (a1 - start) * frame_ms),
            })
    overlaps.sort(key=lambda o: o["start_ms"])

    return Diarisation(
        available=True,
        caller_ms=sum(b - a for a, b in caller_runs) * frame_ms,
        agent_ms=sum(b - a for a, b in agent_runs) * frame_ms,
        both_ms=sum(1 for on in both_active if on) * frame_ms,
        speech_ms=sum(1 for f in speech) * frame_ms,
        separation=round(separation, 4),
        accuracy=round(accuracy, 3),
        overlaps=overlaps,
        frames=len(frames),
    )
