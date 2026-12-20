"""Cross-checks the synthesizer's ground truth against the audio and against itself."""

import aura_py
import numpy as np
import pytest
from numpy.typing import NDArray

from aura_lab.harness import SyntheticCase, Tracker, concatenate, evaluate, synthetic_cases


@pytest.fixture(scope="module")
def cases() -> dict[str, SyntheticCase]:
    return {case.name: case for case in synthetic_cases()}


def epoch_tracker(gci_time_sec: NDArray[np.float64], cycles: int, max_gap_sec: float) -> Tracker:
    """F0 from the spacing of true epochs: independent of the analytic F0 curve."""

    def track(
        _audio: NDArray[np.float32], _rate: float, times: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        intervals = (gci_time_sec[cycles:] - gci_time_sec[:-cycles]) / cycles
        centres = 0.5 * (gci_time_sec[cycles:] + gci_time_sec[:-cycles])
        f0_hz = np.interp(times, centres, 1.0 / intervals)
        edge = np.searchsorted(gci_time_sec, times).clip(1, gci_time_sec.size - 1)
        gap = gci_time_sec[edge] - gci_time_sec[edge - 1]
        inside = (times >= gci_time_sec[0]) & (times <= gci_time_sec[-1]) & (gap < max_gap_sec)
        return np.where(inside, f0_hz, 0.0)

    return track


def test_epoch_spacing_agrees_with_the_f0_curve(cases: dict[str, SyntheticCase]) -> None:
    for case in cases.values():
        cycles = 2 if case.name == "fry" else 1  # Alternating cycles average out over a pair
        metrics = evaluate(epoch_tracker(case.gci_time_sec, cycles, 0.05), [case])[case.name]
        assert metrics.gpe_50c_pct == 0.0, case.name
        assert metrics.oer_pct == 0.0, case.name
        assert metrics.fpe_rmse_cents < 0.5, case.name
        assert metrics.vde_pct < 3.0, case.name  # Only the partial cycles at segment edges


def test_unprotected_fry_tracking_shows_up_as_octave_errors(
    cases: dict[str, SyntheticCase],
) -> None:
    case = cases["fry"]

    def subharmonic(
        _audio: NDArray[np.float32], _rate: float, _times: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return case.reference_f0_hz() / 2.0

    metrics = evaluate(subharmonic, [case])["fry"]
    assert metrics.oer_pct == 100.0
    assert metrics.gpe_50c_pct == 100.0


def test_unvoiced_segments_have_no_epochs_and_zero_f0(cases: dict[str, SyntheticCase]) -> None:
    case = cases["breaths"]
    assert np.all(case.f0_hz[: int(0.25 * case.sample_rate_hz)] == 0.0)
    assert np.all((case.gci_time_sec > 0.25) & (case.gci_time_sec < 0.75))
    assert np.std(case.audio[:24000]) > 0.01


@pytest.mark.parametrize(("doubling", "period"), [(0.0, 400), (0.2, 800)])
def test_audio_repeats_with_the_true_period(doubling: float, period: int) -> None:
    spec = aura_py.LfVocalSpec()
    spec.f0_hz = 240.0  # Exactly 400 samples at 96 kHz
    spec.period_doubling = doubling
    audio = np.asarray(aura_py.synthesize_lf_vocal(spec).audio)
    steady = audio[48000:]
    assert np.max(np.abs(steady[period:] - steady[:-period])) < 1.0e-6
    if doubling > 0.0:
        assert np.max(np.abs(steady[400:] - steady[:-400])) > 0.01


def test_invalid_specs_are_rejected() -> None:
    spec = aura_py.LfVocalSpec()
    spec.f0_hz = float("nan")
    with pytest.raises(ValueError, match="out of range"):
        aura_py.synthesize_lf_vocal(spec)
    with pytest.raises(ValueError, match="at least one"):
        concatenate("empty", "S01", [])
