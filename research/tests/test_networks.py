"""Compares the C++ networks with a plain NumPy reading of the weights in models/manifest.json."""

import json
from pathlib import Path
from typing import Any

import aura_py
import numpy as np
import pytest
from numpy.typing import NDArray

REPO = Path(__file__).resolve().parents[2]
Array = NDArray[np.float64]


def load(model_id: str) -> dict[str, Array]:
    manifest = json.loads((REPO / "models" / "manifest.json").read_text(encoding="utf-8"))
    entry: dict[str, Any] = next(m for m in manifest["models"] if m["id"] == model_id)
    weights = entry["weights"]
    data = (REPO / weights["file"]).read_bytes()
    dtype = np.dtype(weights["dtype"]).newbyteorder("<")
    return {
        tensor["name"]: np.frombuffer(
            data, dtype, count=int(np.prod(tensor["shape"])), offset=tensor["offset"]
        )
        .reshape(tensor["shape"])
        .astype(np.float64)
        for tensor in weights["tensors"]
    }


def conv(x: Array, weight: Array, bias: Array, stride: int = 1, groups: int = 1) -> Array:
    """torch.nn.functional.conv1d without padding, for x of shape [channels, length]."""
    taps = weight.shape[2]
    windows = np.lib.stride_tricks.sliding_window_view(x, taps, axis=1)[:, ::stride]
    if groups == 1:
        dense: Array = np.einsum("oct,cpt->op", weight, windows) + bias[:, None]
        return dense
    depthwise: Array = np.einsum("ct,cpt->cp", weight[:, 0], windows) + bias[:, None]
    return depthwise


def sigmoid(x: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-x))


def reference_gains(features: NDArray[np.float32]) -> Array:
    w = load("AuraBleedSidechain-RT")
    x = features.astype(np.float64).T
    for name in ("conv1", "conv2"):
        depthwise = w[f"{name}.depthwise.weight"]
        x = np.pad(x, ((0, 0), (depthwise.shape[2] - 1, 0)))
        x = conv(x, depthwise, w[f"{name}.depthwise.bias"], groups=x.shape[0])
        x = np.maximum(conv(x, w[f"{name}.pointwise.weight"], w[f"{name}.pointwise.bias"]), 0.0)
    state = np.zeros(124)
    rows = []
    for frame in x.T:
        a = np.split(w["gru.weight_ih_l0"] @ frame + w["gru.bias_ih_l0"], 3)
        b = np.split(w["gru.weight_hh_l0"] @ state + w["gru.bias_hh_l0"], 3)
        reset, update = sigmoid(a[0] + b[0]), sigmoid(a[1] + b[1])
        state = (1.0 - update) * np.tanh(a[2] + reset * b[2]) + update * state
        rows.append(sigmoid(w["output.weight"] @ state + w["output.bias"]))
    gains: Array = -40.0 * np.log(10.0) / 20.0 * np.array(rows)
    return gains


def reference_logits(features: NDArray[np.float32]) -> tuple[Array, Array]:
    w = load("AuraPitchVerifier-RT")
    pitch, classes = [], []
    for t in range(features.shape[0]):
        frames = [features[t - lag] if t >= lag else np.zeros((7, 360)) for lag in range(3)]
        x = np.pad(np.concatenate(frames).astype(np.float64), ((0, 0), (2, 2)))
        x = np.maximum(conv(x, w["stem.weight"], w["stem.bias"], stride=2), 0.0)
        for i in range(6):
            depthwise = w[f"body.{i}.depthwise.weight"]
            half = depthwise.shape[2] // 2
            y = conv(
                np.pad(x, ((0, 0), (half, half))),
                depthwise,
                w[f"body.{i}.depthwise.bias"],
                stride=2 if i < 2 else 1,
                groups=x.shape[0],
            )
            y = conv(y, w[f"body.{i}.pointwise.weight"], w[f"body.{i}.pointwise.bias"])
            y = np.maximum(y, 0.0)
            x = x + y if i >= 2 else y
        pitch.append(conv(x, w["pitch.weight"], w["pitch.bias"]).T.reshape(-1))
        classes.append(w["classes.weight"] @ x.mean(axis=1) + w["classes.bias"])
    return np.array(pitch), np.array(classes)


@pytest.fixture(scope="module")
def audio() -> NDArray[np.float32]:
    rng = np.random.default_rng(1)
    t = np.arange(16000 // 128 * 128) / 16000.0
    voice = sum(np.sin(2.0 * np.pi * 220.0 * k * t) / k for k in range(1, 9))
    bursts = rng.normal(0.0, 0.5, t.size) * np.exp(-((t * 4.0) % 1.0) * 10.0)
    return (0.1 * voice + 0.2 * bursts).astype(np.float32)


def test_bleed_network_matches_the_reference(audio: NDArray[np.float32]) -> None:
    features = aura_py.bleed_features(audio)
    gains = aura_py.bleed_log_gains(features)
    np.testing.assert_allclose(gains, reference_gains(features), atol=1.0e-3)
    assert np.ptp(gains) > 1.0  # The input exercises the network


def test_pitch_verifier_matches_the_reference(audio: NDArray[np.float32]) -> None:
    features = aura_py.verifier_features(audio)[:40]
    pitch, classes = aura_py.verifier_logits(features)
    expected_pitch, expected_classes = reference_logits(features)
    np.testing.assert_allclose(pitch, expected_pitch, atol=1.0e-3, rtol=1.0e-4)
    np.testing.assert_allclose(classes, expected_classes, atol=1.0e-3, rtol=1.0e-4)


@pytest.mark.parametrize("model_id", ["AuraBleedSidechain-RT", "AuraPitchVerifier-RT"])
def test_reference_matches_pytorch(model_id: str) -> None:
    torch = pytest.importorskip("torch")
    from aura_train import models

    network: Any = {
        "AuraBleedSidechain-RT": models.BleedSidechain,
        "AuraPitchVerifier-RT": models.PitchVerifier,
    }[model_id]()
    network.load_state_dict({k: torch.from_numpy(v) for k, v in load(model_id).items()})
    network.double().eval()
    rng = np.random.default_rng(2)
    shape = (30, 32) if model_id == "AuraBleedSidechain-RT" else (6, 7, 360)
    features = rng.normal(0.0, 0.5, shape).astype(np.float32)
    with torch.no_grad():
        result = network(torch.from_numpy(features).double()[None])
    if model_id == "AuraBleedSidechain-RT":
        np.testing.assert_allclose(reference_gains(features), result[0].numpy(), atol=1.0e-9)
    else:
        pitch, classes = reference_logits(features)
        np.testing.assert_allclose(pitch, result[0][0].numpy(), atol=1.0e-9)
        np.testing.assert_allclose(classes, result[1][0].numpy(), atol=1.0e-9)
