"""Builds the before/after demo in docs/demo: an out-of-tune synthetic phrase tuned by aura_cli.

    python research/demo/pitch_demo.py path/to/aura_cli

Needs the `python` CMake preset (aura_py on PYTHONPATH) and matplotlib. The pitch of both files is
measured here with a plain autocorrelation, not with AURA's own detector.
"""

import subprocess
import sys
import wave
from pathlib import Path

import aura_py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RATE = 48000
OUT = Path(__file__).resolve().parents[2] / "docs" / "demo"
# (MIDI note, error in cents, seconds): a phrase in A minor
PHRASE = [
    (57, 38, 0.6),
    (60, -42, 0.6),
    (64, 35, 0.6),
    (62, -30, 0.6),
    (60, 44, 0.6),
    (57, -36, 1.0),
]


def sing() -> np.ndarray:
    parts = []
    for note, error, seconds in PHRASE:
        spec = aura_py.LfVocalSpec()
        spec.sample_rate_hz = float(RATE)
        spec.duration_sec = seconds
        spec.f0_hz = 440.0 * 2 ** ((note - 69 + error / 100) / 12)
        spec.vibrato_depth_cents = 12.0
        spec.aspiration_level = 0.01
        audio = np.array(aura_py.synthesize_lf_vocal(spec).audio, dtype=np.float64)
        fade = np.linspace(0.0, 1.0, RATE // 50)
        audio[: fade.size] *= fade
        audio[-fade.size :] *= fade[::-1]
        parts.append(audio)
    return np.concatenate(parts)


def write_wav(path: Path, audio: np.ndarray) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes((audio * 32767).astype("<i2").tobytes())


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as stream:
        assert (stream.getnchannels(), stream.getsampwidth()) == (1, 2)
        return np.frombuffer(stream.readframes(stream.getnframes()), "<i2") / 32768


def midi_track(audio: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Pitch in MIDI notes at each time, from the autocorrelation peak between 90 and 450 Hz."""
    size = 2048
    low, high = RATE // 450, RATE // 90
    track = []
    for time in times:
        start = int(time * RATE) - size // 2
        frame = audio[start : start + size + high]
        head = frame[:size]
        score = np.array(
            [
                head
                @ frame[lag : lag + size]
                / np.sqrt((head @ head) * (frame[lag : lag + size] @ frame[lag : lag + size]))
                for lag in range(low - 1, high)
            ]
        )
        # The shortest strong peak, so that a multiple of the period is not taken for the period
        inner = score[1:-1]
        peaks = np.flatnonzero((inner >= score[:-2]) & (inner >= score[2:])) + 1
        best = peaks[score[peaks] >= 0.97 * score[peaks].max()][0]
        a, b, c = score[best - 1 : best + 2]
        lag = best + low - 1 + 0.5 * (a - c) / (a - 2 * b + c)
        track.append(69 + 12 * np.log2(RATE / lag / 440))
    return np.array(track)


def main(cli: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    before, after = OUT / "before.wav", OUT / "after.wav"
    write_wav(before, sing())
    subprocess.run(
        [cli, before, after, "--key", "a", "--scale", "minor", "--retune-ms", "10"], check=True
    )
    # Steady part of each note: the onset, where any tuner is still gliding, is left out
    times, targets, begin = [], [], 0.0
    for note, _, seconds in PHRASE:
        steady = np.arange(begin + 0.2, begin + seconds - 0.08, 0.01)
        times.append(steady)
        targets.append(np.full(steady.size, float(note)))
        begin += seconds
    figure, axis = plt.subplots(figsize=(9, 3.6), layout="constrained")
    for path, color, label in ((before, "#c2410c", "before"), (after, "#1d4ed8", "after")):
        audio = read_wav(path)
        tracks = [midi_track(audio, steady) for steady in times]
        errors = 100 * (np.concatenate(tracks) - np.concatenate(targets))
        print(
            f"{label}: mean |error| {np.abs(errors).mean():.1f} cents, "
            f"worst {np.abs(errors).max():.1f}, frames {errors.size}"
        )
        for k, (steady, track) in enumerate(zip(times, tracks, strict=True)):
            axis.plot(steady, track, color=color, lw=2, label=label if k == 0 else None)
    for k, (steady, target) in enumerate(zip(times, targets, strict=True)):
        axis.plot(
            steady, target, color="#6b7280", lw=1, ls="--", label="target" if k == 0 else None
        )
    axis.set(xlabel="Time (s)", ylabel="Pitch (MIDI note)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncols=3, loc="upper right")
    figure.savefig(OUT / "pitch.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1])
