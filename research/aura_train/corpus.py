"""The on-disk cache that prepare.py writes and the batch generator reads.

Audio is 16 kHz, 16 bit, all clips back to back. Pitch and phonation labels come every 32 samples;
label k describes the instant of sample 32 k. F0 is -1 and the class is -1 where the truth is
unknown; F0 is 0 where there is no pitch.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

LABEL_HOP = 32
RIR_SAMPLES = 8000
SILENCE, UNVOICED, MODAL, FRY, UNKNOWN = 0, 1, 2, 3, -1

REAL_VOICE, SYNTHETIC_VOICE = 0, 1
DRUMS, OTHER_BLEED = 0, 1


@dataclass(frozen=True)
class Clip:
    audio: NDArray[np.int16]  # A whole number of label hops
    group: int
    is_held_out: bool
    f0_hz: NDArray[np.float32] | None = None
    classes: NDArray[np.int8] | None = None


@dataclass(frozen=True)
class ClipSet:
    audio: NDArray[np.int16]
    start: NDArray[np.int64]
    length: NDArray[np.int64]
    group: NDArray[np.int64]
    is_held_out: NDArray[np.bool_]
    f0_hz: NDArray[np.float32]
    classes: NDArray[np.int8]


def to_pcm(audio: NDArray[np.float32], peak: float = 0.7) -> NDArray[np.int16]:
    """Normalises the peak and drops the incomplete last hop."""
    audio = audio[: audio.size // LABEL_HOP * LABEL_HOP]
    highest = float(np.max(np.abs(audio), initial=0.0))
    scale = 32767.0 * peak / highest if highest > 0.0 else 0.0
    return np.rint(audio * scale).astype(np.int16)


def write_clips(directory: Path, name: str, clips: Iterable[Clip]) -> int:
    """Streams the clips to disk and returns how many there were."""
    start: list[int] = []
    length: list[int] = []
    group: list[int] = []
    held_out: list[bool] = []
    f0_hz: list[NDArray[np.float32]] = []
    classes: list[NDArray[np.int8]] = []
    position = 0
    with (directory / f"{name}.pcm").open("wb") as stream:
        for clip in clips:
            if clip.audio.size == 0:
                continue
            stream.write(clip.audio.astype("<i2").tobytes())
            start.append(position)
            length.append(clip.audio.size)
            group.append(clip.group)
            held_out.append(clip.is_held_out)
            if clip.f0_hz is not None and clip.classes is not None:
                if clip.f0_hz.size * LABEL_HOP != clip.audio.size:
                    raise ValueError("labels and audio differ in length")
                f0_hz.append(clip.f0_hz)
                classes.append(clip.classes)
            position += clip.audio.size
    np.savez(
        directory / f"{name}.npz",
        start=np.array(start, dtype=np.int64),
        length=np.array(length, dtype=np.int64),
        group=np.array(group, dtype=np.int64),
        is_held_out=np.array(held_out, dtype=np.bool_),
        f0_hz=np.concatenate(f0_hz) if f0_hz else np.zeros(0, np.float32),
        classes=np.concatenate(classes) if classes else np.zeros(0, np.int8),
    )
    return len(start)


def read_clips(directory: Path, name: str) -> ClipSet:
    with np.load(directory / f"{name}.npz") as index:
        return ClipSet(
            audio=np.fromfile(directory / f"{name}.pcm", dtype="<i2").astype(np.int16, copy=False),
            **{key: index[key] for key in index.files},
        )
