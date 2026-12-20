import numpy as np
import pytest

from aura_lab.metrics import null_residual_db, pitch_metrics


def shifted(f0_hz: float, cents: float) -> float:
    return float(f0_hz * 2.0 ** (cents / 1200.0))


def test_each_error_type_is_counted_once_and_in_its_own_metric() -> None:
    reference = np.array([200.0] * 8 + [0.0, 0.0])
    estimate = np.array(
        [
            200.0,
            shifted(200.0, 3.0),
            shifted(200.0, -4.0),
            shifted(200.0, 49.9),
            shifted(200.0, 50.1),  # Gross, not an octave
            100.0,  # Octave down
            shifted(200.0, 1240.0),  # Still within the octave band
            0.0,  # Miss
            0.0,
            150.0,  # False alarm
        ]
    )
    result = pitch_metrics(reference, estimate)
    assert result.gpe_50c_pct == pytest.approx(100.0 * 3 / 7)
    assert result.oer_pct == pytest.approx(100.0 * 2 / 7)
    assert result.fpe_rmse_cents == pytest.approx(np.sqrt((9 + 16 + 49.9**2) / 4))
    assert result.vde_pct == pytest.approx(20.0)


def test_perfect_track_scores_zero() -> None:
    track = np.array([0.0, 110.0, 220.0])
    result = pitch_metrics(track, track)
    assert (result.gpe_50c_pct, result.oer_pct, result.fpe_rmse_cents, result.vde_pct) == (0,) * 4


def test_rates_are_undefined_without_commonly_voiced_frames() -> None:
    result = pitch_metrics(np.array([100.0, 0.0]), np.array([0.0, 100.0]))
    assert np.isnan(result.gpe_50c_pct)
    assert np.isnan(result.fpe_rmse_cents)
    assert result.vde_pct == 100.0


@pytest.mark.parametrize("bad", [[np.nan], [-1.0], [np.inf], [1.0, 2.0], []])
def test_invalid_tracks_are_rejected(bad: list[float]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        pitch_metrics(np.array([100.0]), np.array(bad))


def test_null_residual_level_and_delay() -> None:
    reference = np.random.default_rng(1).uniform(-0.5, 0.5, 4800).astype(np.float32)
    delayed = np.concatenate((np.zeros(106, dtype=np.float32), reference[:-106]))
    assert null_residual_db(reference, delayed, delay_samples=106) == float("-inf")
    assert null_residual_db(reference, delayed) > 0.0
    scaled = (reference.astype(np.float64) * 1.001).astype(np.float32)
    assert null_residual_db(reference, scaled) == pytest.approx(-60.0, abs=0.01)
    with pytest.raises(ValueError, match="silent"):
        null_residual_db(np.zeros(8, dtype=np.float32), np.zeros(8, dtype=np.float32))
