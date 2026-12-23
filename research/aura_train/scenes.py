"""Mixes voices, bleed and rooms into training scenes, entirely on the training device.

Every random choice derives from (seed, step) on the CPU, so a resumed run continues with exactly
the batches that an uninterrupted one would have seen.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from aura_train import corpus
from aura_train.corpus import LABEL_HOP


@dataclass(frozen=True)
class Recipe:
    snr_db: tuple[float, float] = (-5.0, 20.0)
    level_db: tuple[float, float] = (-36.0, -1.0)  # Peak of the mixture
    drum_share: float = 0.75
    synthetic_share: float = 0.35
    clean_share: float = 0.08
    bleed_only_share: float = 0.06
    dry_share: float = 0.2
    held_out: bool = False


@dataclass(frozen=True)
class Scene:
    mixture: Tensor  # [batch, samples]
    voice: Tensor  # The same voice at the same level, without bleed
    f0_hz: Tensor  # [batch, samples / 32]
    classes: Tensor


class SceneMixer:
    def __init__(self, cache_dir: Path, device: torch.device) -> None:
        if not (cache_dir / "complete.json").exists():
            raise RuntimeError("the cache is missing or incomplete: run the prepare step first")
        self.device = device
        self.voices = corpus.read_clips(cache_dir, "voices")
        self.bleed = corpus.read_clips(cache_dir, "bleed")
        with np.load(cache_dir / "rooms.npz") as rooms:
            self._room_held_out: NDArray[np.bool_] = rooms["is_held_out"]
            self._rooms = torch.from_numpy(rooms["responses"]).to(device)
        self._voice_audio = torch.from_numpy(self.voices.audio).to(device)
        self._bleed_audio = torch.from_numpy(self.bleed.audio).to(device)
        self._f0_hz = torch.from_numpy(self.voices.f0_hz).to(device)
        self._classes = torch.from_numpy(self.voices.classes).to(device)

    def _pick(
        self,
        rng: np.random.Generator,
        clips: corpus.ClipSet,
        wanted_group: NDArray[np.int64],
        held_out: bool,
    ) -> NDArray[np.int64]:
        """One clip per wanted group; longer clips are drawn proportionally more often."""
        chosen = np.zeros(wanted_group.size, dtype=np.int64)
        for group in np.unique(wanted_group):
            wanted = wanted_group == group
            usable = np.flatnonzero(clips.is_held_out == held_out)
            same = usable[clips.group[usable] == group]
            pool = same if same.size else usable
            if pool.size == 0:
                raise RuntimeError("the cache has no clips for this split")
            weight = np.minimum(clips.length[pool], 30 * 16000).astype(np.float64)
            chosen[wanted] = rng.choice(pool, size=int(wanted.sum()), p=weight / weight.sum())
        return chosen

    def _tensor(self, values: NDArray[np.int64] | NDArray[np.float32]) -> Tensor:
        return torch.from_numpy(values).to(self.device)

    def mix(self, seed: int, step: int, batch: int, samples: int, recipe: Recipe) -> Scene:
        if samples % LABEL_HOP != 0:
            raise ValueError("samples must be a multiple of the label hop")
        rng = np.random.default_rng([seed, step])
        ramp = torch.arange(samples, device=self.device)

        synthetic = (rng.random(batch) < recipe.synthetic_share).astype(np.int64)
        voice_clip = self._pick(rng, self.voices, synthetic, recipe.held_out)
        length = self.voices.length[voice_clip]
        # Long clips are cropped; short ones land at a random place in silence.
        spare = (length - samples) // LABEL_HOP
        first = np.where(spare >= 0, 1, -1) * rng.integers(0, np.abs(spare) + 1) * LABEL_HOP
        index = self._tensor(first)[:, None] + ramp
        inside = (index >= 0) & (index < self._tensor(length)[:, None])
        absolute = self._tensor(self.voices.start[voice_clip])[:, None] + index
        absolute = torch.where(inside, absolute, 0)
        voice = self._voice_audio[absolute].float() / 32768.0 * inside
        label_inside = inside[:, ::LABEL_HOP]
        label_index = absolute[:, ::LABEL_HOP] // LABEL_HOP
        f0_hz = torch.where(label_inside, self._f0_hz[label_index], 0.0)
        classes = torch.where(label_inside, self._classes[label_index].long(), corpus.SILENCE)

        kind = rng.random(batch)
        has_voice = kind >= recipe.bleed_only_share
        has_bleed = (kind < recipe.bleed_only_share) | (kind < 1.0 - recipe.clean_share)
        present = self._tensor(has_voice.astype(np.int64)).bool()[:, None]
        voice = voice * present
        f0_hz = torch.where(present, f0_hz, 0.0)
        classes = torch.where(present, classes, corpus.SILENCE)

        bleed = self._bleed(rng, batch, samples, recipe)
        sounding = (classes != corpus.SILENCE).repeat_interleave(LABEL_HOP, dim=1)
        voice_level = _rms(voice, sounding)
        voice_level = torch.where(voice_level > 1.0e-5, voice_level, 0.1)
        snr = self._tensor(rng.uniform(*recipe.snr_db, size=batch).astype(np.float32))
        gain = voice_level / _rms(bleed).clamp(min=1.0e-5) * 10.0 ** (-snr / 20.0)
        gain = gain * self._tensor(has_bleed.astype(np.float32))
        generator = torch.Generator(self.device).manual_seed(int(rng.integers(2**62)))
        noise = torch.randn(voice.shape, device=self.device, generator=generator)
        noise_db = self._tensor(rng.uniform(-75.0, -40.0, size=batch).astype(np.float32))
        noise = noise * (voice_level * 10.0 ** (noise_db / 20.0))[:, None]
        mixture = voice + bleed * gain[:, None] + noise

        level = self._tensor(rng.uniform(*recipe.level_db, size=batch).astype(np.float32))
        scale = 10.0 ** (level / 20.0) / mixture.abs().amax(dim=1).clamp(min=1.0e-6)
        return Scene(mixture * scale[:, None], voice * scale[:, None], f0_hz, classes)

    def _bleed(self, rng: np.random.Generator, batch: int, samples: int, recipe: Recipe) -> Tensor:
        group = (rng.random(batch) >= recipe.drum_share).astype(np.int64)
        clip = self._pick(rng, self.bleed, group, recipe.held_out)
        length = self.bleed.length[clip]
        first = self._tensor(rng.integers(0, length))[:, None]
        ramp = torch.arange(samples, device=self.device)
        looped = (first + ramp) % self._tensor(length)[:, None]
        dry = self._bleed_audio[self._tensor(self.bleed.start[clip])[:, None] + looped]
        dry = dry.float() / 32768.0
        rooms = np.flatnonzero(self._room_held_out == recipe.held_out)
        if rooms.size == 0:
            raise RuntimeError("the cache has no rooms for this split")
        room = self._rooms[self._tensor(rng.choice(rooms, size=batch))]
        size = samples + corpus.RIR_SAMPLES
        wet = torch.fft.irfft(torch.fft.rfft(dry, n=size) * torch.fft.rfft(room, n=size), n=size)
        is_dry = self._tensor((rng.random(batch) < recipe.dry_share).astype(np.int64)).bool()
        return torch.where(is_dry[:, None], dry, wet[:, :samples])


def _rms(audio: Tensor, where: Tensor | None = None) -> Tensor:
    if where is None:
        return audio.square().mean(dim=1).sqrt()
    return ((audio.square() * where).sum(dim=1) / where.sum(dim=1).clamp(min=1)).sqrt()
