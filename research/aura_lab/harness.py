"""Runs pitch trackers over synthetic vocals whose ground truth is known analytically.

The cases reproduce the signal-level stress of some AVBC-v1 scenarios. They complement the
recorded corpus and do not replace it.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import aura_py
import numpy as np
from numpy.typing import NDArray

from aura_lab.metrics import PitchMetrics, pitch_metrics

FRAME_PERIOD_SEC = 0.5e-3

Tracker = Callable[[NDArray[np.float32], float, NDArray[np.float64]], NDArray[np.float64]]
"""Maps (audio, sample_rate_hz, frame_times_sec) to F0 in Hz per frame, 0 where unvoiced."""


@dataclass(frozen=True)
class SyntheticCase:
    name: str
    scenario: str
    sample_rate_hz: float
    audio: NDArray[np.float32]
    f0_hz: NDArray[np.float64]
    gci_time_sec: NDArray[np.float64]

    def frame_times_sec(self) -> NDArray[np.float64]:
        count = int(self.audio.size / self.sample_rate_hz / FRAME_PERIOD_SEC)
        return np.arange(count, dtype=np.float64) * FRAME_PERIOD_SEC

    def reference_f0_hz(self) -> NDArray[np.float64]:
        index = np.rint(self.frame_times_sec() * self.sample_rate_hz).astype(np.int64)
        return self.f0_hz[index]


def concatenate(name: str, scenario: str, specs: Sequence[aura_py.LfVocalSpec]) -> SyntheticCase:
    """Renders the specs back to back into one case."""
    if not specs:
        raise ValueError("a case needs at least one segment")
    sample_rate_hz = specs[0].sample_rate_hz
    if any(spec.sample_rate_hz != sample_rate_hz for spec in specs):
        raise ValueError("all segments of a case must share one sample rate")
    audio: list[NDArray[np.float32]] = []
    f0_hz: list[NDArray[np.float64]] = []
    gci_time_sec: list[NDArray[np.float64]] = []
    offset = 0
    for spec in specs:
        vocal = aura_py.synthesize_lf_vocal(spec)
        audio.append(np.asarray(vocal.audio))
        f0_hz.append(np.asarray(vocal.f0_hz))
        gci_time_sec.append(np.asarray(vocal.gci_time_sec) + offset / sample_rate_hz)
        offset += vocal.audio.size
    return SyntheticCase(
        name=name,
        scenario=scenario,
        sample_rate_hz=sample_rate_hz,
        audio=np.concatenate(audio),
        f0_hz=np.concatenate(f0_hz),
        gci_time_sec=np.concatenate(gci_time_sec),
    )


def _spec(f0_hz: float, **overrides: object) -> aura_py.LfVocalSpec:
    spec = aura_py.LfVocalSpec()
    spec.f0_hz = f0_hz
    for key, value in overrides.items():
        if not hasattr(spec, key):
            raise AttributeError(key)
        setattr(spec, key, value)
    return spec


def synthetic_cases() -> list[SyntheticCase]:
    breath = _spec(200.0, duration_sec=0.25, voicing_level=0.0, aspiration_level=0.3)
    return [
        concatenate("bass", "S01", [_spec(65.0, rd=1.2)]),
        concatenate("tenor", "S01", [_spec(220.0)]),
        concatenate("soprano", "S01", [_spec(880.0, rd=0.9)]),
        concatenate("falsetto", "S03", [_spec(520.0, rd=2.5, aspiration_level=0.02)]),
        concatenate("vibrato", "S04", [_spec(330.0, vibrato_depth_cents=100.0)]),
        concatenate("slide", "S05", [_spec(150.0, glide_st_per_sec=24.0, duration_sec=0.5)]),
        concatenate("breaths", "S08", [breath, _spec(247.0, duration_sec=0.5), breath]),
        concatenate("fry", "S09", [_spec(90.0, period_doubling=0.2, amplitude_alternation=0.4)]),
    ]


def evaluate(tracker: Tracker, cases: Sequence[SyntheticCase]) -> dict[str, PitchMetrics]:
    """Scores the tracker on every case, keyed by case name."""
    return {
        case.name: pitch_metrics(
            case.reference_f0_hz(),
            tracker(case.audio, case.sample_rate_hz, case.frame_times_sec()),
        )
        for case in cases
    }
