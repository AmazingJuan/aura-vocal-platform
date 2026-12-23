"""Scores the finished models on singers, drum packs and rooms that training never used.

The pitch tracker and the mask filter that run here are the C++ ones. Models are evaluated with
their weights rounded to the precision that ships.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aura_py
import numpy as np
import torch
from numpy.typing import NDArray

from aura_lab.metrics import pitch_metrics
from aura_train import corpus
from aura_train.frontend import BleedFrontend, VerifierFrontend
from aura_train.models import CLASSES, MAX_CUT_DB, BleedSidechain, PitchVerifier
from aura_train.scenes import Recipe, Scene, SceneMixer
from aura_train.training import CENTS_PER_BIN, MIN_PITCH_HZ, load_average, verifier_labels

REQUIRED_REDUCTION_PCT = 65.0  # Issue #9, at +5 dB drum bleed
MAX_RECALL_LOSS_PCT = 2.0  # Dropping difficult frames must not pass for accuracy
SEED = 20_091
SCENE_SAMPLES = 4 * 16000
BATCH = 16


@dataclass
class Score:
    """Pooled frames of one condition."""

    reference: list[NDArray[np.float64]]
    estimate: list[NDArray[np.float64]]

    def add(self, audio: NDArray[np.float32], labels: NDArray[np.float32]) -> None:
        f0_hz, delay = aura_py.track_pitch(audio)
        described = (np.arange(f0_hz.size) + 1) * 8 - delay * 16000.0
        index = np.rint(described / corpus.LABEL_HOP).astype(np.int64)
        known = (index >= 0) & (index < labels.size)
        known[known] &= labels[index[known]] >= 0.0
        self.reference.append(labels[index[known]].astype(np.float64))
        self.estimate.append(f0_hz[known])

    def summary(self) -> dict[str, float]:
        reference = np.concatenate(self.reference)
        estimate = np.concatenate(self.estimate)
        metrics = pitch_metrics(reference, estimate)
        voiced = reference > 0.0
        return {
            "gpe_pct": metrics.gpe_50c_pct,
            "octave_pct": metrics.oer_pct,
            "voicing_error_pct": metrics.vde_pct,
            "voiced_recall_pct": 100.0 * float(np.mean(estimate[voiced] > 0.0)),
        }


def _rounded(state: dict[str, torch.Tensor], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {key: value.to(dtype).float() for key, value in state.items()}


def _ideal_gains(scene: Scene, frontend: BleedFrontend) -> torch.Tensor:
    """What a perfect estimator could do with the same bands, filter and timing."""
    voice = frontend.band_power(scene.voice)
    rest = frontend.band_power(scene.mixture - scene.voice)
    gain = 0.5 * torch.log((voice + 1.0e-12) / (voice + rest + 1.0e-12))
    return gain.clamp(min=-MAX_CUT_DB * math.log(10.0) / 20.0)


def _evaluate_bleed(
    model: BleedSidechain, mixer: SceneMixer, recipe: Recipe, batches: int
) -> dict[str, dict[str, float]]:
    frontend = BleedFrontend().to(mixer.device)
    scores = {key: Score([], []) for key in ("nsdf_alone", "with_model", "with_ideal_mask")}
    for step in range(batches):
        scene = mixer.mix(SEED, step, BATCH, SCENE_SAMPLES, recipe)
        gains = model(frontend(scene.mixture)).cpu().numpy()
        ideal = _ideal_gains(scene, frontend).cpu().numpy()
        mixture = scene.mixture.cpu().numpy()
        labels = scene.f0_hz.cpu().numpy()
        for row in range(BATCH):
            scores["nsdf_alone"].add(mixture[row], labels[row])
            masked = aura_py.apply_bleed_mask(mixture[row], gains[row])
            scores["with_model"].add(masked, labels[row])
            masked = aura_py.apply_bleed_mask(mixture[row], ideal[row])
            scores["with_ideal_mask"].add(masked, labels[row])
    return {key: score.summary() for key, score in scores.items()}


def _evaluate_verifier(
    model: PitchVerifier, mixer: SceneMixer, recipe: Recipe, batches: int
) -> dict[str, Any]:
    frontend = VerifierFrontend().to(mixer.device)
    errors: list[NDArray[np.float32]] = []
    right = np.zeros(len(CLASSES))
    known = np.zeros(len(CLASSES))
    for step in range(batches):
        scene = mixer.mix(SEED, step, BATCH, SCENE_SAMPLES, recipe)
        logits, class_logits = model(frontend(scene.mixture))
        f0_hz, classes = verifier_labels(scene, logits.shape[1])
        peak = logits.argmax(dim=-1, keepdim=True)
        around = (peak + torch.arange(-2, 3, device=peak.device)).clamp(0, logits.shape[-1] - 1)
        weight = torch.softmax(logits.gather(-1, around), dim=-1)
        position = (weight * around).sum(dim=-1)
        voiced = f0_hz > MIN_PITCH_HZ
        truth = 1200.0 / CENTS_PER_BIN * torch.log2(f0_hz.clamp(min=1.0) / MIN_PITCH_HZ)
        errors.append(((position - truth)[voiced].abs() * CENTS_PER_BIN).cpu().numpy())
        is_right = class_logits.argmax(dim=-1) == classes
        for index in range(len(CLASSES)):
            frames = classes == index
            known[index] += int(frames.sum())
            right[index] += int((is_right & frames).sum())
    cents = np.concatenate(errors)
    return {
        "pitch_within_50c_pct": 100.0 * float(np.mean(cents <= 50.0)),
        "octave_error_pct": 100.0 * float(np.mean(np.abs(cents - 1200.0) <= 50.0)),
        "class_recall_pct": {
            name: 100.0 * float(right[index] / known[index])
            for index, name in enumerate(CLASSES)
            if known[index] > 0
        },
    }


@torch.no_grad()
def evaluate(mixer: SceneMixer, run_dir: Path, batches: int) -> dict[str, Any]:
    bleed = BleedSidechain().to(mixer.device).eval()
    bleed.load_state_dict(_rounded(load_average("bleed", run_dir)[0], torch.float16))
    verifier = PitchVerifier().to(mixer.device).eval()
    verifier.load_state_dict(_rounded(load_average("verifier", run_dir)[0], torch.float32))

    report: dict[str, Any] = {"bleed": {}, "verifier": {}}
    for title, snr_db, clean_share in (
        ("clean", 60.0, 1.0),
        ("drums_15dB", 15.0, 0.0),
        ("drums_5dB", 5.0, 0.0),
        ("drums_0dB", 0.0, 0.0),
    ):
        recipe = Recipe(
            snr_db=(snr_db, snr_db),
            level_db=(-6.0, -6.0),
            drum_share=1.0,
            synthetic_share=0.0,
            clean_share=clean_share,
            bleed_only_share=0.0,
            held_out=True,
        )
        report["bleed"][title] = _evaluate_bleed(bleed, mixer, recipe, batches)
        report["verifier"][title] = _evaluate_verifier(verifier, mixer, recipe, batches)
        print(f"  {title}: {json.dumps(report['bleed'][title], indent=2)}", flush=True)
        print(f"  {title}: verifier {json.dumps(report['verifier'][title])}", flush=True)

    # Only synthetic voices have certain labels for fry and breath.
    synthetic = Recipe(
        snr_db=(5.0, 5.0),
        level_db=(-6.0, -6.0),
        drum_share=1.0,
        synthetic_share=1.0,
        clean_share=0.0,
        bleed_only_share=0.0,
        held_out=True,
    )
    scores = _evaluate_verifier(verifier, mixer, synthetic, batches)
    report["verifier"]["synthetic_drums_5dB"] = scores
    print(f"  synthetic voices, +5 dB: verifier {json.dumps(scores)}", flush=True)

    target = report["bleed"]["drums_5dB"]
    before, after = target["nsdf_alone"], target["with_model"]
    reduction = (
        100.0 * (1.0 - after["gpe_pct"] / before["gpe_pct"]) if before["gpe_pct"] > 0.0 else 0.0
    )
    recall_loss = before["voiced_recall_pct"] - after["voiced_recall_pct"]
    report["gate"] = {
        "gpe_reduction_pct": reduction,
        "required_reduction_pct": REQUIRED_REDUCTION_PCT,
        "voiced_recall_loss_pct": recall_loss,
        "max_recall_loss_pct": MAX_RECALL_LOSS_PCT,
        "passed": reduction >= REQUIRED_REDUCTION_PCT and recall_loss <= MAX_RECALL_LOSS_PCT,
    }
    path = run_dir / "evaluation.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"  gate at +5 dB: {json.dumps(report['gate'])}", flush=True)
    return report
