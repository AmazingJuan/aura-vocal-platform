"""The training loops. Interrupting is safe: the next call resumes from the last checkpoint."""

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from aura_train import corpus
from aura_train.frontend import (
    BLEED_HOP,
    VERIFIER_HOP,
    VERIFIER_WINDOW,
    BleedFrontend,
    MaskFilter,
    VerifierFrontend,
)
from aura_train.models import PITCH_BINS, BleedSidechain, PitchVerifier, parameter_count
from aura_train.scenes import Recipe, Scene, SceneMixer

NSDF_WINDOW = 512
NSDF_MAX_LAG = 356  # 45 Hz
MIN_PITCH_HZ = 46.0
CENTS_PER_BIN = 20.0
CLASS_WEIGHTS = (2.0, 4.0, 1.0, 4.0)  # Sustained modal voice dominates the recordings


@dataclass(frozen=True)
class Plan:
    steps: int
    batch: int
    samples: int
    learning_rate: float
    seed: int
    warmup: int = 500
    ema: float = 0.999
    checkpoint_every: int = 1000


class BleedObjective(nn.Module):
    """Spectral distance to the clean voice plus the distance of their pitch correlograms."""

    def __init__(self) -> None:
        super().__init__()
        self.model = BleedSidechain()
        self.frontend = BleedFrontend()
        self.filter = MaskFilter()
        self.register_buffer("window", torch.hann_window(NSDF_WINDOW))

    def _correlogram(self, audio: Tensor) -> Tensor:
        frames = audio.unfold(-1, NSDF_WINDOW, NSDF_WINDOW // 4) * self.window
        power = torch.fft.rfft(frames, n=2 * NSDF_WINDOW).abs().square()
        correlation = torch.fft.irfft(power)[..., :NSDF_MAX_LAG]
        return correlation[..., 8:] / (correlation[..., :1] + 1.0e-4)

    def forward(self, scene: Scene) -> Tensor:
        level = scene.voice.square().mean(dim=1, keepdim=True).sqrt()
        fallback = scene.mixture.square().mean(dim=1, keepdim=True).sqrt()
        scale = torch.where(level > 1.0e-5, level, fallback).clamp(min=1.0e-6)
        filtered = self.filter(scene.mixture, self.model(self.frontend(scene.mixture))) / scale
        voice = scene.voice / scale
        compressed = [
            (self.frontend.band_power(audio) + 1.0e-5).pow(0.15) for audio in (filtered, voice)
        ]
        spectral = (compressed[0] - compressed[1]).abs().mean()

        ours = self._correlogram(filtered)
        truth = self._correlogram(voice)
        centre = NSDF_WINDOW // 2 // corpus.LABEL_HOP
        voiced = scene.f0_hz[:, centre :: NSDF_WINDOW // 4 // corpus.LABEL_HOP] > 0.0
        voiced = voiced[:, : ours.shape[1]].float()
        distance = (ours - truth).abs().mean(dim=-1)
        pitch = (distance * voiced).sum() / voiced.sum().clamp(min=1.0)
        return spectral + 4.0 * pitch


def verifier_labels(scene: Scene, hops: int) -> tuple[Tensor, Tensor]:
    """F0 and class at the centre of each analysis window; the first windows see only silence."""
    ends = (torch.arange(hops, device=scene.f0_hz.device) + 1) * VERIFIER_HOP
    index = (ends - VERIFIER_WINDOW // 2) // corpus.LABEL_HOP
    before = index < 0
    index = index.clamp(min=0)
    f0_hz = torch.where(before, -1.0, scene.f0_hz[:, index])
    return f0_hz, torch.where(before, corpus.UNKNOWN, scene.classes[:, index])


class VerifierObjective(nn.Module):
    """Cross-entropy of the pitch posterior and of the phonation class."""

    def __init__(self) -> None:
        super().__init__()
        self.model = PitchVerifier()
        self.frontend = VerifierFrontend()
        self.register_buffer("bins", torch.arange(PITCH_BINS, dtype=torch.float32))
        self.register_buffer("class_weights", torch.tensor(CLASS_WEIGHTS))

    def forward(self, scene: Scene) -> Tensor:
        pitch, classes = self.model(self.frontend(scene.mixture))
        f0_hz, target_class = verifier_labels(scene, pitch.shape[1])
        position = 1200.0 / CENTS_PER_BIN * torch.log2(f0_hz.clamp(min=1.0) / MIN_PITCH_HZ)
        usable = (f0_hz > 0.0) & (position >= 0.0) & (position <= PITCH_BINS - 1)
        target = torch.exp(-0.5 * (self.bins - position[..., None]).square())
        target = target / target.sum(dim=-1, keepdim=True).clamp(min=1.0e-6)
        entropy = -(target * torch.log_softmax(pitch, dim=-1)).sum(dim=-1)
        pitch_loss = (entropy * usable).sum() / usable.sum().clamp(min=1)
        known = target_class != corpus.UNKNOWN
        weight = self.class_weights[target_class.clamp(min=0)] * known
        class_loss = nn.functional.cross_entropy(
            classes.flatten(0, 1),
            target_class.flatten(),
            weight=self.class_weights,
            ignore_index=corpus.UNKNOWN,
            reduction="sum",
        ) / weight.sum().clamp(min=1.0)
        return pitch_loss + class_loss


OBJECTIVES: dict[str, Callable[[], nn.Module]] = {
    "bleed": BleedObjective,
    "verifier": VerifierObjective,
}


def _rate(step: int, plan: Plan) -> float:
    if step < plan.warmup:
        return (step + 1) / plan.warmup
    progress = (step - plan.warmup) / max(1, plan.steps - plan.warmup)
    return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))


def train(name: str, mixer: SceneMixer, plan: Plan, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / f"{name}.last.pt"
    device = mixer.device
    torch.manual_seed(plan.seed)
    objective = OBJECTIVES[name]().to(device)
    model = objective.model
    average = {key: value.clone() for key, value in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan.learning_rate, weight_decay=1.0e-3)
    first = 0
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if state["plan"] != asdict(plan):
            raise RuntimeError(f"{checkpoint_path} belongs to other settings; delete it to restart")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        average = state["average"]
        first = state["step"]
    print(
        f"{model.model_id}: {parameter_count(model)} parameters, steps {first}..{plan.steps}",
        flush=True,
    )

    recipe = Recipe()
    total = torch.zeros((), device=device)
    began = time.monotonic()
    for step in range(first, plan.steps):
        for group in optimizer.param_groups:
            group["lr"] = plan.learning_rate * _rate(step, plan)
        scene = mixer.mix(plan.seed, step, plan.batch, plan.samples, recipe)
        loss = objective(scene)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError(f"step {step}: the gradient is not finite")
        optimizer.step()
        with torch.no_grad():
            decay = min(plan.ema, (step + 1) / (step + 10))
            for key, value in model.state_dict().items():
                average[key].lerp_(value, 1.0 - decay)
        total += loss.detach()
        done = step + 1
        if done % 100 == 0 or done == plan.steps:
            count = (done - 1) % 100 + 1
            speed = (done - first) / (time.monotonic() - began)
            left = (plan.steps - done) / speed / 60.0
            used = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(
                f"  step {done:6d}  loss {total.item() / count:.4f}  {speed:.1f} steps/s  "
                f"{left:.0f} min left  {used:.1f} GB",
                flush=True,
            )
            total.zero_()
        if done % plan.checkpoint_every == 0 or done == plan.steps:
            partial = checkpoint_path.with_suffix(".part")
            torch.save(
                {
                    "plan": asdict(plan),
                    "step": done,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "average": average,
                },
                partial,
            )
            partial.replace(checkpoint_path)


def load_average(name: str, run_dir: Path) -> tuple[dict[str, Tensor], dict[str, float]]:
    """The averaged weights of a finished run, and its settings."""
    path = run_dir / f"{name}.last.pt"
    if not path.exists():
        raise RuntimeError(f"{path} does not exist: train the {name} model first")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["step"] < state["plan"]["steps"]:
        raise RuntimeError(f"the {name} run stopped at step {state['step']}: train again to finish")
    return state["average"], state["plan"]


assert VERIFIER_HOP % BLEED_HOP == 0
