"""Batched GPU version of the C++ features in aura_analysis.

The windows, band weights and frequency positions come from aura_py, so the C++ code stays the
single source of the feature definitions (ADR-001); tests/test_training.py checks that both
versions produce the same numbers.
"""

import aura_py
import numpy as np
import torch
from torch import Tensor, nn

BLEED_WINDOW = 128
BLEED_HOP = 32
BLEED_BANDS = 32
MASK_TAPS = 64
MASK_FADE = 16
VERIFIER_WINDOW = 1024
VERIFIER_HOP = 128
POWER_FLOOR = 1.0e-10


def _log_feature(power: Tensor) -> Tensor:
    return 0.1 * torch.log(power + POWER_FLOOR) + 1.0


def _frames(audio: Tensor, window: int, hop: int) -> Tensor:
    """Frame t ends with hop t; the past before the first sample is silent."""
    padded = nn.functional.pad(audio, (window - hop, 0))
    return padded.unfold(-1, window, hop)


class BleedFrontend(nn.Module):
    """[batch, samples] at 16 kHz -> [batch, hops, 32], as aura_py.bleed_features."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("window", torch.from_numpy(np.array(aura_py.bleed_window())))
        self.register_buffer("weights", torch.from_numpy(np.array(aura_py.bleed_weights())))

    def band_power(self, audio: Tensor) -> Tensor:
        spectrum = torch.fft.rfft(_frames(audio, BLEED_WINDOW, BLEED_HOP) * self.window)
        return (spectrum.real.square() + spectrum.imag.square()) @ self.weights.T

    def forward(self, audio: Tensor) -> Tensor:
        return _log_feature(self.band_power(audio))


class MaskFilter(nn.Module):
    """Differentiable minimum-phase mask, as aura_py.apply_bleed_mask."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("weights", torch.from_numpy(np.array(aura_py.bleed_weights())))
        fold = torch.zeros(BLEED_WINDOW)
        fold[0] = fold[BLEED_WINDOW // 2] = 1.0
        fold[1 : BLEED_WINDOW // 2] = 2.0
        self.register_buffer("fold", fold)
        fade = torch.ones(BLEED_HOP)
        fade[:MASK_FADE] = torch.arange(1, MASK_FADE + 1) / (MASK_FADE + 1)
        self.register_buffer("fade", fade)

    def forward(self, audio: Tensor, log_gains: Tensor) -> Tensor:
        batch, hops, _ = log_gains.shape
        cepstrum = torch.fft.irfft(torch.complex(*_with_zero(log_gains @ self.weights)))
        response = torch.exp(torch.fft.rfft(cepstrum * self.fold))
        taps = torch.fft.irfft(response)[..., :MASK_TAPS]
        identity = torch.zeros_like(taps[:, :1])
        identity[..., 0] = 1.0
        # The gains of hop t act on hop t + 1, fading in from those of hop t - 1.
        delayed = torch.cat([identity, identity, taps[:, : hops - 1]], dim=1)
        size = 2 * BLEED_WINDOW
        segments = torch.fft.rfft(_frames(audio, MASK_TAPS - 1 + BLEED_HOP, BLEED_HOP), n=size)
        spectra = torch.fft.rfft(delayed, n=size)
        valid = slice(MASK_TAPS - 1, MASK_TAPS - 1 + BLEED_HOP)
        old = torch.fft.irfft(segments * spectra[:, :-1], n=size)[..., valid]
        new = torch.fft.irfft(segments * spectra[:, 1:], n=size)[..., valid]
        return (old + self.fade * (new - old)).reshape(batch, -1)


def _with_zero(real: Tensor) -> tuple[Tensor, Tensor]:
    return real, torch.zeros_like(real)


class VerifierFrontend(nn.Module):
    """[batch, samples] at 16 kHz -> [batch, hops, 7, 360], as aura_py.verifier_features."""

    def __init__(self) -> None:
        super().__init__()
        positions = torch.from_numpy(np.array(aura_py.verifier_positions()))
        lower = positions.clamp(min=0.0).floor()
        self.register_buffer("window", torch.from_numpy(np.array(aura_py.verifier_window())))
        self.register_buffer("lower", lower.long())
        self.register_buffer("fraction", positions.clamp(min=0.0) - lower)
        self.register_buffer("outside", positions < 0.0)

    def forward(self, audio: Tensor) -> Tensor:
        spectrum = torch.fft.rfft(_frames(audio, VERIFIER_WINDOW, VERIFIER_HOP) * self.window)
        log_power = _log_feature(spectrum.real.square() + spectrum.imag.square())
        low = log_power[..., self.lower]
        high = log_power[..., self.lower + 1]
        features = low + self.fraction * (high - low)
        floor = _log_feature(torch.zeros((), device=audio.device))
        return torch.where(self.outside, floor, features)
