"""Stride-one phoneme decoders: a GRU control and an array-gated causal TCN.

Tomris-Preview is a research hypothesis, not established scientific priority.
Both encoders use the same trainable session affine adapter and 41-class CTC head.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from paralysis_pipeline.data import N_CLASSES, N_FEATURES


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "tomris-preview"
    hidden: int = 128
    layers: int = 4
    dropout: float = 0.1
    session_dropout: float = 0.2
    array_gates: bool = True
    multiscale: bool = True

    def __post_init__(self) -> None:
        if self.architecture not in ("gru", "tomris-preview", "tomris-fusion", "asg"):
            raise ValueError(
                "architecture must be gru, tomris-preview or tomris-fusion (asg alias)"
            )
        if self.hidden < 8 or self.hidden % 8 or self.layers < 1:
            raise ValueError("hidden must be a positive multiple of 8; layers must be positive")
        if not 0 <= self.dropout < 1 or not 0 <= self.session_dropout < 1:
            raise ValueError("dropout probabilities must be in [0, 1)")

    @property
    def display_name(self) -> str:
        if self.architecture == "gru":
            return "GRU-CTC"
        if self.architecture == "asg":
            return "ASG-CTC (legacy)"
        if self.architecture == "tomris-fusion":
            return "Tomris-Fusion"
        return "Tomris-Preview"


def time_mask(lengths: Tensor, time: int) -> Tensor:
    return torch.arange(time, device=lengths.device)[None, :] < lengths[:, None]


class CausalBlock(nn.Module):
    def __init__(self, hidden: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.left = 4 * dilation
        self.norm = nn.LayerNorm(hidden)
        self.depthwise = nn.Conv1d(hidden, hidden, 5, dilation=dilation, groups=hidden)
        self.mix = nn.Linear(hidden, hidden * 2)
        self.out = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        y = self.norm(x) * mask
        y = self.depthwise(nn.functional.pad(y.transpose(1, 2), (self.left, 0)))
        value, gate = self.mix(y.transpose(1, 2)).chunk(2, dim=-1)
        y = self.out(torch.tanh(value) * torch.sigmoid(gate))
        return (x + self.dropout(y)) * mask


class PhonemeDecoder(nn.Module):
    """Unseen sessions use a fixed identity adapter, learned through session dropout.

    Groups follow feature_layout(): four 64-channel arrays for each feature type.
    Gates are conditioned on the current frame, so future/padded frames cannot leak.
    """

    def __init__(self, config: ModelConfig, n_sessions: int) -> None:
        super().__init__()
        if n_sessions < 1:
            raise ValueError("n_sessions must be positive")
        self.config = config
        self.unknown = n_sessions
        self.session_affine = nn.Embedding(n_sessions + 1, 2 * N_FEATURES, padding_idx=n_sessions)
        nn.init.zeros_(self.session_affine.weight)
        if config.architecture == "gru":
            self.projection = nn.Linear(N_FEATURES, config.hidden)
            self.encoder = nn.GRU(
                config.hidden,
                config.hidden,
                config.layers,
                batch_first=True,
                dropout=config.dropout if config.layers > 1 else 0,
            )
        else:
            self.groups = nn.ModuleList([nn.Linear(64, config.hidden // 8) for _ in range(8)])
            self.gates = nn.Linear(config.hidden, 8)
            self.blocks = nn.ModuleList(
                [
                    CausalBlock(config.hidden, 2**i if config.multiscale else 1, config.dropout)
                    for i in range(config.layers)
                ]
            )
            if config.architecture == "tomris-fusion":
                # A single unidirectional layer supplies full-prefix memory after
                # physical-group weighting and local multiscale feature extraction.
                # No hidden cuDNN dropout state: external block/session dropout replays.
                self.memory = nn.GRU(config.hidden, config.hidden, batch_first=True)
        self.norm = nn.LayerNorm(config.hidden)
        self.head = nn.Linear(config.hidden, N_CLASSES)

    def forward(self, features: Tensor, lengths: Tensor, sessions: Tensor) -> Tensor:
        if features.ndim != 3 or features.shape[-1] != N_FEATURES:
            raise ValueError("features must have shape (batch, time, 512)")
        if lengths.shape != (len(features),) or sessions.shape != lengths.shape:
            raise ValueError("lengths and sessions must have one entry per trial")
        if torch.any(lengths < 1) or torch.any(lengths > features.shape[1]):
            raise ValueError("feature lengths are outside the padded time dimension")
        if torch.any(sessions < 0) or torch.any(sessions > self.unknown):
            raise ValueError("session index outside training vocabulary")
        if self.training and self.config.session_dropout:
            sessions = sessions.masked_fill(
                torch.rand(sessions.shape, device=sessions.device) < self.config.session_dropout,
                self.unknown,
            )
        gain, bias = self.session_affine(sessions).chunk(2, dim=-1)
        x = features * (1 + 0.1 * torch.tanh(gain[:, None])) + bias[:, None]
        mask = time_mask(lengths, features.shape[1]).unsqueeze(-1)
        x = x * mask
        if self.config.architecture == "gru":
            x, _ = self.encoder(torch.tanh(self.projection(x)))
        else:
            parts = [layer(chunk) for layer, chunk in zip(self.groups, x.chunk(8, -1), strict=True)]
            x = torch.cat(parts, dim=-1)
            if self.config.array_gates:
                gates = torch.softmax(self.gates(x), -1) * 8
                x = (x.reshape(*x.shape[:2], 8, -1) * gates.unsqueeze(-1)).flatten(2)
            x = x * mask
            for block in self.blocks:
                x = block(x, mask)
            if self.config.architecture == "tomris-fusion":
                memory, _ = self.memory(x)
                x = (x + memory) * mask
        return self.head(self.norm(x))
