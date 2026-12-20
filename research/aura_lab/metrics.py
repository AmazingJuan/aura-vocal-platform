"""Objective metrics of the AVBC-v1 benchmark (docs/05 section 2.2).

Pitch tracks are arrays of F0 in Hz on a common frame grid; 0 marks an unvoiced frame.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

GROSS_ERROR_CENTS = 50.0
OCTAVE_ERROR_RANGE_CENTS = (1150.0, 1250.0)


@dataclass(frozen=True)
class PitchMetrics:
    """Percentages are 0..100. Rates are NaN when no frame qualifies for them."""

    gpe_50c_pct: float
    """Gross pitch errors among frames voiced in both tracks."""
    oer_pct: float
    """Octave errors among frames voiced in both tracks."""
    fpe_rmse_cents: float
    """RMS error over the frames that are not gross errors."""
    vde_pct: float
    """Voicing decision errors (false alarms plus misses) among all frames."""


def pitch_metrics(
    reference_f0_hz: NDArray[np.float64], estimated_f0_hz: NDArray[np.float64]
) -> PitchMetrics:
    if reference_f0_hz.shape != estimated_f0_hz.shape or reference_f0_hz.ndim != 1:
        raise ValueError("tracks must be one-dimensional and share one frame grid")
    if reference_f0_hz.size == 0:
        raise ValueError("tracks must not be empty")
    for track in (reference_f0_hz, estimated_f0_hz):
        if not np.all(np.isfinite(track) & (track >= 0.0)):
            raise ValueError("F0 values must be finite and non-negative")

    reference_voiced = reference_f0_hz > 0.0
    estimated_voiced = estimated_f0_hz > 0.0
    vde_pct = 100.0 * float(np.mean(reference_voiced != estimated_voiced))

    both = reference_voiced & estimated_voiced
    if not np.any(both):
        return PitchMetrics(float("nan"), float("nan"), float("nan"), vde_pct)
    error_cents = np.abs(1200.0 * np.log2(estimated_f0_hz[both] / reference_f0_hz[both]))
    gross = error_cents > GROSS_ERROR_CENTS
    low, high = OCTAVE_ERROR_RANGE_CENTS
    octave = (error_cents >= low) & (error_cents <= high)
    fine = error_cents[~gross]
    return PitchMetrics(
        gpe_50c_pct=100.0 * float(np.mean(gross)),
        oer_pct=100.0 * float(np.mean(octave)),
        fpe_rmse_cents=float(np.sqrt(np.mean(fine**2))) if fine.size else float("nan"),
        vde_pct=vde_pct,
    )


def null_residual_db(
    reference: NDArray[np.float32], output: NDArray[np.float32], delay_samples: int = 0
) -> float:
    """SNR_null: residual energy of output minus the delayed reference, relative to the latter.

    Returns -inf for a bit-exact match.
    """
    if reference.shape != output.shape or reference.ndim != 1:
        raise ValueError("signals must be one-dimensional and equally long")
    if not 0 <= delay_samples < reference.size:
        raise ValueError("delay_samples must lie inside the signal")
    delayed = reference[: reference.size - delay_samples].astype(np.float64)
    residual = output[delay_samples:].astype(np.float64) - delayed
    reference_energy = float(np.sum(delayed**2))
    if reference_energy == 0.0:
        raise ValueError("the reference is silent, so the ratio is undefined")
    residual_energy = float(np.sum(residual**2))
    if residual_energy == 0.0:
        return float("-inf")
    return 10.0 * float(np.log10(residual_energy / reference_energy))
