"""The bridge must expose the production C++ behaviour unchanged."""

import aura_py
import numpy as np
import pytest

from aura_lab.metrics import null_residual_db

SAMPLE_RATES_HZ = [44100.0, 48000.0, 88200.0, 96000.0, 176400.0, 192000.0]


def noise(count: int, seed: int = 0) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
    return np.random.default_rng(seed).uniform(-1.0, 1.0, count).astype(np.float32)


def test_module_reports_version_and_simd_target() -> None:
    assert aura_py.version().startswith("0.1.0")
    assert aura_py.active_simd_target()


@pytest.mark.parametrize("size", [32, 480, 1024, 4096])
def test_fft_matches_numpy_and_round_trips(size: int) -> None:
    fft = aura_py.RealFft(size)
    signal = noise(size)
    spectrum = np.asarray(fft.forward(signal))
    expected = np.fft.rfft(signal.astype(np.float64))
    assert spectrum[0] == pytest.approx(expected[0].real, abs=1e-3)
    assert spectrum[1] == pytest.approx(expected[-1].real, abs=1e-3)
    np.testing.assert_allclose(spectrum[2::2], expected[1:-1].real, atol=1e-3)
    np.testing.assert_allclose(spectrum[3::2], expected[1:-1].imag, atol=1e-3)
    assert null_residual_db(signal, np.asarray(fft.inverse(spectrum))) <= -130.0


def test_invalid_arguments_raise() -> None:
    with pytest.raises(ValueError, match="multiple of 32"):
        aura_py.RealFft(100)
    with pytest.raises(ValueError, match="length"):
        aura_py.RealFft(64).forward(noise(32))
    with pytest.raises(ValueError, match="sample_rate_hz"):
        aura_py.SidechainDecimator(8000.0)
    with pytest.raises(TypeError):
        # Float64 input is refused rather than silently converted
        aura_py.SidechainDecimator(48000.0).process(np.zeros(8))  # type: ignore[arg-type]


@pytest.mark.parametrize("sample_rate_hz", SAMPLE_RATES_HZ)
def test_streaming_is_bit_identical_for_random_blocks(sample_rate_hz: float) -> None:
    signal = noise(int(sample_rate_hz / 4))
    rng = np.random.default_rng(3)
    whole = np.asarray(aura_py.SidechainDecimator(sample_rate_hz).process(signal))
    decimator = aura_py.SidechainDecimator(sample_rate_hz)
    framer = aura_py.SubBlockFramer(sample_rate_hz)
    decimated = []
    hops = []
    position = 0
    while position < signal.size:
        block = signal[position : position + int(rng.integers(1, 4097))]
        position += block.size
        decimated.append(np.asarray(decimator.process(block)))
        hops.extend(framer.process(block))
    np.testing.assert_array_equal(np.concatenate(decimated), whole)
    assert whole.size == 4000
    reassembled = np.concatenate([np.asarray(hop) for _, hop in hops])
    assert null_residual_db(signal, reassembled) == float("-inf")
    assert [start for start, _ in hops] == [int(k * sample_rate_hz) // 2000 for k in range(500)]


def test_breaker_is_transparent_until_a_fault() -> None:
    breaker = aura_py.OutputCircuitBreaker(48000.0)
    signal = noise(512)
    output, verdict = breaker.process(signal)
    assert verdict == aura_py.BreakerVerdict.Clean
    assert null_residual_db(signal, np.asarray(output)) == float("-inf")
    signal[100] = np.nan
    output, verdict = breaker.process(signal)
    assert verdict == aura_py.BreakerVerdict.StateResetRequired
    assert not np.any(output)
