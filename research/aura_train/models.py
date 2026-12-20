"""The two networks. Both are causal and use only layers with a small, plain C++ kernel."""

import math

import torch
from torch import Tensor, nn

from aura_train.frontend import BLEED_BANDS

MAX_CUT_DB = 40.0
PITCH_BINS = 360
HARMONICS = 7
CONTEXT_FRAMES = 3
CLASSES = ("Silence", "Unvoiced", "Modal", "VocalFryM0")


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class _CausalSeparableConv(nn.Module):
    """Depthwise convolution over time, then a 1x1 convolution."""

    def __init__(self, inputs: int, outputs: int, kernel: int) -> None:
        super().__init__()
        self.history = kernel - 1
        self.depthwise = nn.Conv1d(inputs, inputs, kernel, groups=inputs)
        self.pointwise = nn.Conv1d(inputs, outputs, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.depthwise(nn.functional.pad(x, (self.history, 0)))
        return torch.relu(self.pointwise(x))


class BleedSidechain(nn.Module):
    """AuraBleedSidechain-RT: [batch, hops, 32] features -> natural-log band gains."""

    model_id = "AuraBleedSidechain-RT"

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = _CausalSeparableConv(BLEED_BANDS, 64, 5)
        self.conv2 = _CausalSeparableConv(64, 64, 3)
        self.gru = nn.GRU(64, 124, batch_first=True)
        self.output = nn.Linear(124, BLEED_BANDS)
        nn.init.constant_(self.output.bias, -3.0)  # Starts out almost transparent

    def forward(self, features: Tensor) -> Tensor:
        x = self.conv2(self.conv1(features.transpose(1, 2))).transpose(1, 2)
        x, _ = self.gru(x)
        return -MAX_CUT_DB * math.log(10.0) / 20.0 * torch.sigmoid(self.output(x))


class _SeparableConv(nn.Module):
    """Depthwise convolution over pitch bins, then a 1x1 convolution; residual where possible."""

    def __init__(self, inputs: int, outputs: int, kernel: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            inputs, inputs, kernel, stride=stride, padding=kernel // 2, groups=inputs
        )
        self.pointwise = nn.Conv1d(inputs, outputs, 1)
        self.is_residual = stride == 1 and inputs == outputs

    def forward(self, x: Tensor) -> Tensor:
        y = torch.relu(self.pointwise(self.depthwise(x)))
        return x + y if self.is_residual else y


class PitchVerifier(nn.Module):
    """AuraPitchVerifier-RT: [batch, hops, 7, 360] features -> pitch logits and class logits."""

    model_id = "AuraPitchVerifier-RT"

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv1d(HARMONICS * CONTEXT_FRAMES, 48, 5, stride=2, padding=2)
        self.body = nn.Sequential(
            _SeparableConv(48, 64, 5, stride=2),
            _SeparableConv(64, 128, 5, stride=2),
            *(_SeparableConv(128, 128, 9) for _ in range(4)),
        )
        self.pitch = nn.Conv1d(128, 8, 1)  # Each of the 45 positions covers 8 pitch bins
        self.classes = nn.Linear(128, len(CLASSES))

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        batch, hops = features.shape[:2]
        context = [
            nn.functional.pad(features, (0, 0, 0, 0, lag, 0))[:, :hops]
            for lag in range(CONTEXT_FRAMES)
        ]
        x = torch.cat(context, dim=2).flatten(0, 1)
        x = self.body(torch.relu(self.stem(x)))
        pitch = self.pitch(x).transpose(1, 2).reshape(batch, hops, PITCH_BINS)
        return pitch, self.classes(x.mean(dim=-1)).reshape(batch, hops, -1)
