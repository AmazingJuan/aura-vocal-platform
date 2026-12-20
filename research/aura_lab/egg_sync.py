"""Verifies that a microphone and an electroglottograph (EGG) track are sample-aligned.

Every take starts and ends with a broadband sync marker that is fed electrically into both recorder
inputs. Aligning on the voice instead cannot reach one sample: at 96 kHz that is 3.6 mm of air, less
than a singer's head moves. The closing marker additionally exposes clock drift within the take.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MARKER_WINDOW_SEC = 0.25
"""The first and last 250 ms of a take hold one marker each and no voice."""
MAX_LAG_SEC = 0.005
MIN_CORRELATION = 0.9


@dataclass(frozen=True)
class SyncReport:
    """Microphone lag behind the EGG track in samples; negative if the microphone leads."""

    start_lag_samples: float
    end_lag_samples: float

    @property
    def worst_lag_samples(self) -> float:
        return max(abs(self.start_lag_samples), abs(self.end_lag_samples))

    @property
    def drift_samples(self) -> float:
        return self.end_lag_samples - self.start_lag_samples


def _marker_lag_samples(mic: NDArray[np.float64], egg: NDArray[np.float64], max_lag: int) -> float:
    mic = mic - np.mean(mic)
    egg = egg - np.mean(egg)
    scale = float(np.sqrt(np.dot(mic, mic) * np.dot(egg, egg)))
    if scale == 0.0:
        raise ValueError("no sync marker found: a track is silent")
    size = 2 * mic.size
    cross = np.fft.irfft(np.fft.rfft(mic, size) * np.conj(np.fft.rfft(egg, size)), size)
    # Magnitude, because the two inputs may have opposite polarity.
    correlation = np.abs(cross[np.arange(-max_lag - 1, max_lag + 2)]) / scale
    peak = 1 + int(np.argmax(correlation[1:-1]))
    if correlation[peak] < MIN_CORRELATION:
        raise ValueError("no sync marker common to both tracks")
    before, centre, after = correlation[peak - 1 : peak + 2]
    curvature = before - 2.0 * centre + after
    fraction = 0.5 * (before - after) / curvature if curvature < 0.0 else 0.0
    return float(peak - 1 - max_lag + np.clip(fraction, -0.5, 0.5))


def measure_sync(
    mic: NDArray[np.float64], egg: NDArray[np.float64], sample_rate_hz: float
) -> SyncReport:
    """Raises ValueError if either end of the take lacks a marker present on both tracks."""
    if mic.shape != egg.shape or mic.ndim != 1:
        raise ValueError("tracks must be one-dimensional and equally long")
    window = int(MARKER_WINDOW_SEC * sample_rate_hz)
    if mic.size < 2 * window:
        raise ValueError("the take is too short to hold two sync markers")
    max_lag = int(MAX_LAG_SEC * sample_rate_hz)
    return SyncReport(
        start_lag_samples=_marker_lag_samples(mic[:window], egg[:window], max_lag),
        end_lag_samples=_marker_lag_samples(mic[-window:], egg[-window:], max_lag),
    )
