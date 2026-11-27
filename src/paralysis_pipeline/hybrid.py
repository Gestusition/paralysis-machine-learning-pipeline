"""Tomris-Hybrid: day-state-conditioned, memory-gated multiscale phoneme decoder.

The architecture keeps the ablation-supported parts of Tomris-Preview (physical
array/type groups and gates, causal multiscale depthwise convolution) and of
Tomris-Fusion (recurrent memory), and adds four mechanisms aimed at the measured
failure profile (generalization to unseen, drifting days; blank-heavy deletions;
substitutions):

1. **Day-State Encoder (DSE)** – an amortized day adapter inferred from *unlabelled*
   summaries of earlier trials of the same day: per-channel FiLM plus a rank-r
   channel remapping for each physical group.
2. **Memory-Gated Scale Mixture (MGSM) ladder** – a causal recurrent state chooses,
   frame by frame, how to mix dilated causal convolution branches.
3. **Articulator-factored CTC head** with fixed phoneme x feature matrix plus
   manner/place/voicing tier CTCs.
4. **Drift-calibrated blank** – the day state shifts the blank logit, targeting the
   deletion increase measured as days drift away from training.

Every component is causal: output frame ``t`` depends on input frames up to the end of
its own 80 ms bin and on earlier trials of the same day only. These are research
hypotheses; their contribution must be shown by the registered ablations.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from paralysis_pipeline import articulatory
from paralysis_pipeline.data import BLANK_ID, N_CLASSES, N_FEATURES

N_GROUPS = 8
GROUP_CHANNELS = N_FEATURES // N_GROUPS
DSE_MODES = ("amortized", "lookup", "none")
ROUTER_MODES = ("drift", "frame", "off")
SCALE_MODES = ("memory", "mean", "single")
BACKBONES = ("mgsm", "gru")


@dataclass(frozen=True)
class HybridConfig:
    """Architecture and ablation switches; defaults are the full Tomris-Hybrid."""

    backbone: str = "mgsm"
    width: int = 384
    stages: int = 3
    control_width: int = 128
    patch_kernel: int = 14
    patch_stride: int = 4
    day_dim: int = 64
    pca_components: int = 64
    dse: str = "amortized"
    remap_rank: int = 4
    router: str = "drift"
    scale_mixing: str = "memory"
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    conv_kernel: int = 5
    articulatory_head: bool = True
    intermediate_ctc: bool = True
    blank_calibration: bool = True
    dropout: float = 0.2
    group_dropout: float = 0.1
    session_dropout: float = 0.3

    def __post_init__(self) -> None:
        object.__setattr__(self, "dilations", tuple(int(d) for d in self.dilations))
        if self.backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {BACKBONES}")
        if self.dse not in DSE_MODES:
            raise ValueError(f"dse must be one of {DSE_MODES}")
        if self.router not in ROUTER_MODES:
            raise ValueError(f"router must be one of {ROUTER_MODES}")
        if self.scale_mixing not in SCALE_MODES:
            raise ValueError(f"scale_mixing must be one of {SCALE_MODES}")
        if self.width < N_GROUPS or self.width % N_GROUPS:
            raise ValueError("width must be a positive multiple of 8")
        if min(self.stages, self.control_width, self.day_dim, self.pca_components) < 1:
            raise ValueError("stages, control_width, day_dim and pca_components must be positive")
        if self.pca_components > N_FEATURES or self.remap_rank < 0:
            raise ValueError("pca_components must be <= 512 and remap_rank nonnegative")
        if self.patch_stride < 1 or self.patch_kernel < self.patch_stride:
            raise ValueError("patch kernel must cover at least one stride")
        if not self.dilations or min(self.dilations) < 1 or self.conv_kernel < 1:
            raise ValueError("dilations and conv_kernel must be positive")
        for value in (self.dropout, self.group_dropout, self.session_dropout):
            if not 0 <= value < 1:
                raise ValueError("dropout probabilities must be in [0, 1)")

    @property
    def display_name(self) -> str:
        return "Tomris-Hybrid" if self.backbone == "mgsm" else "GRU control (Hybrid recipe)"


def time_mask(lengths: Tensor, time: int) -> Tensor:
    return torch.arange(time, device=lengths.device)[None, :] < lengths[:, None]


def output_lengths(lengths: Tensor, stride: int) -> Tensor:
    return torch.div(lengths + stride - 1, stride, rounding_mode="floor")


def trial_summary(frames: Tensor, pca_mean: Tensor, pca_basis: Tensor) -> Tensor:
    """Label-free per-trial statistics: mean, log-std and PCA second moments.

    ``frames`` has shape (..., F, 512); the result has shape (..., 1024 + components).
    """
    mean = frames.mean(-2)
    log_std = torch.log(frames.std(-2, unbiased=False) + 1e-3)
    projected = (frames - pca_mean) @ pca_basis
    moments = torch.log1p(projected.square().mean(-2))
    return torch.cat([mean, log_std, moments], -1)


class DayStateEncoder(nn.Module):
    """Permutation-invariant attention pooling of earlier same-day trial summaries."""

    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        summary = 2 * N_FEATURES + config.pca_components
        self.register_buffer("pca_mean", torch.zeros(N_FEATURES))
        self.register_buffer("pca_basis", torch.eye(N_FEATURES)[:, : config.pca_components])
        self.encode = nn.Sequential(
            nn.LayerNorm(summary),
            nn.Linear(summary, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.score = nn.Linear(128, 1)
        self.out = nn.Linear(128, config.day_dim)
        self.prior = nn.Parameter(torch.zeros(config.day_dim))

    def set_pca(self, mean: Tensor, basis: Tensor) -> None:
        if mean.shape != self.pca_mean.shape or basis.shape != self.pca_basis.shape:
            raise ValueError("PCA statistics do not match the configured shape")
        self.pca_mean.copy_(mean)
        self.pca_basis.copy_(basis)

    def forward(self, context: Tensor | None, context_mask: Tensor | None, batch: int) -> Tensor:
        prior = self.prior.expand(batch, -1)
        if context is None or context.shape[1] == 0:
            return prior
        if context_mask is None or context_mask.shape != context.shape[:2]:
            raise ValueError("context_mask must have shape (batch, K)")
        hidden = self.encode(trial_summary(context, self.pca_mean, self.pca_basis))
        scores = self.score(hidden).squeeze(-1).masked_fill(~context_mask, float("-inf"))
        has_context = context_mask.any(-1)
        weights = torch.softmax(scores.masked_fill(~has_context[:, None], 0), -1)
        pooled = (weights.unsqueeze(-1) * hidden).sum(1)
        return torch.where(has_context[:, None], prior + self.out(pooled), prior)


class DayAdapter(nn.Module):
    """Hypernetwork: per-channel FiLM and per-group rank-r channel remapping."""

    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.rank = config.remap_rank
        self.film = nn.Linear(config.day_dim, 2 * N_FEATURES)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        if self.rank:
            size = N_GROUPS * GROUP_CHANNELS * self.rank
            self.u = nn.Linear(config.day_dim, size)
            self.v = nn.Linear(config.day_dim, size)
            nn.init.zeros_(self.u.weight)
            nn.init.zeros_(self.u.bias)

    def forward(self, x: Tensor, z: Tensor) -> Tensor:
        gain, bias = self.film(z).chunk(2, -1)
        x = x * (1 + 0.2 * torch.tanh(gain[:, None])) + bias[:, None]
        if not self.rank:
            return x
        shape = (len(z), N_GROUPS, GROUP_CHANNELS, self.rank)
        u = self.u(z).view(shape)
        v = self.v(z).view(shape) / GROUP_CHANNELS**0.5
        grouped = x.unflatten(-1, (N_GROUPS, GROUP_CHANNELS))
        coefficients = torch.einsum("btgc,bgcr->btgr", grouped, v)
        return (grouped + torch.einsum("btgr,bgcr->btgc", coefficients, u)).flatten(-2)


class MGSMStage(nn.Module):
    """Scale-mixed causal depthwise conv (mixture chosen by memory) + GLU + GRU memory."""

    def __init__(self, config: HybridConfig, memory_width: int) -> None:
        super().__init__()
        width = config.width
        self.mode = config.scale_mixing
        dilations = config.dilations[:1] if self.mode == "single" else config.dilations
        self.pads = [(config.conv_kernel - 1) * d for d in dilations]
        self.norm = nn.LayerNorm(width)
        self.branches = nn.ModuleList(
            nn.Conv1d(width, width, config.conv_kernel, dilation=d, groups=width) for d in dilations
        )
        if self.mode == "memory":
            self.mixer = nn.Linear(memory_width + config.day_dim, len(dilations))
        self.mix = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.memory = nn.GRU(width, width, batch_first=True)
        self.memory_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self, x: Tensor, memory: Tensor, z: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        y = (self.norm(x) * mask).transpose(1, 2)
        outputs = torch.stack(
            [
                conv(nn.functional.pad(y, (pad, 0))).transpose(1, 2)
                for conv, pad in zip(self.branches, self.pads, strict=True)
            ],
            -1,
        )
        if self.mode == "memory":
            context = torch.cat([memory, z[:, None].expand(-1, x.shape[1], -1)], -1)
            weights = torch.softmax(self.mixer(context), -1)
        else:
            weights = torch.full(
                (*x.shape[:2], outputs.shape[-1]), 1 / outputs.shape[-1], device=x.device
            )
        mixed = (outputs * weights.unsqueeze(-2)).sum(-1)
        value, gate = self.mix(mixed).chunk(2, -1)
        x = (x + self.dropout(self.out(torch.tanh(value) * torch.sigmoid(gate)))) * mask
        hidden, _ = self.memory(x)
        x = self.memory_norm(x + self.dropout(hidden)) * mask
        return x, hidden * mask, weights


class HybridDecoder(nn.Module):
    """Tomris-Hybrid (``backbone='mgsm'``) or its matched GRU control (``'gru'``)."""

    def __init__(self, config: HybridConfig, n_sessions: int = 1) -> None:
        super().__init__()
        if n_sessions < 1:
            raise ValueError("n_sessions must be positive")
        self.config = config
        self.unknown = n_sessions
        width, day = config.width, config.day_dim
        if config.dse == "amortized":
            self.day_encoder = DayStateEncoder(config)
        elif config.dse == "lookup":
            self.day_table = nn.Embedding(n_sessions + 1, day, padding_idx=n_sessions)
            nn.init.zeros_(self.day_table.weight)
        if config.dse != "none":
            self.adapter = DayAdapter(config)
        self.patch = nn.Conv1d(
            N_FEATURES, width, config.patch_kernel, stride=config.patch_stride, groups=N_GROUPS
        )
        self.input_norm = nn.LayerNorm(width)
        if config.backbone == "mgsm":
            if config.router != "off":
                self.control = nn.GRU(width + day, config.control_width, batch_first=True)
                router_in = width + (config.control_width + day if config.router == "drift" else 0)
                self.router = nn.Linear(router_in, N_GROUPS)
            self.stages = nn.ModuleList(
                MGSMStage(config, config.control_width if i == 0 else width)
                for i in range(config.stages)
            )
            if config.router == "off":
                # Without a control GRU, stage 1 reads the day state through a projection.
                self.control_proxy = nn.Linear(width, config.control_width)
        else:
            self.layers = nn.ModuleList(
                nn.GRU(width, width, batch_first=True) for _ in range(config.stages)
            )
            self.layer_norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(config.stages))
            self.day_input = nn.Linear(day, width)
        self.dropout = nn.Dropout(config.dropout)
        if config.intermediate_ctc:
            self.inter_norm = nn.LayerNorm(width)
            self.inter_head = nn.Linear(width, N_CLASSES)
            self.self_condition = nn.Linear(N_CLASSES, width)
        self.final_norm = nn.LayerNorm(width)
        if config.articulatory_head:
            self.register_buffer(
                "feature_matrix", torch.as_tensor(articulatory.feature_matrix()).T.contiguous()
            )
            for tier in articulatory.TIERS:
                self.register_buffer(
                    f"tier_{tier}", torch.as_tensor(articulatory.tier_projection(tier)).T
                )
            self.articulator = nn.Linear(width, articulatory.N_ARTICULATORY)
            self.residual_head = nn.Linear(width, N_CLASSES)
        else:
            self.head = nn.Linear(width, N_CLASSES)
        if config.blank_calibration:
            self.blank_shift = nn.Linear(day, 1)
            nn.init.zeros_(self.blank_shift.weight)
            nn.init.zeros_(self.blank_shift.bias)

    def day_state(
        self,
        batch: int,
        context: Tensor | None,
        context_mask: Tensor | None,
        sessions: Tensor | None,
    ) -> Tensor:
        if self.config.dse == "amortized":
            return self.day_encoder(context, context_mask, batch)
        if self.config.dse == "lookup":
            if sessions is None or sessions.shape != (batch,):
                raise ValueError("lookup day states need one session index per trial")
            if torch.any(sessions < 0) or torch.any(sessions > self.unknown):
                raise ValueError("session index outside training vocabulary")
            if self.training and self.config.session_dropout:
                drop = torch.rand(sessions.shape, device=sessions.device)
                sessions = sessions.masked_fill(drop < self.config.session_dropout, self.unknown)
            return self.day_table(sessions)
        return torch.zeros(batch, self.config.day_dim, device=self.patch.weight.device)

    def _group_dropout(self, x: Tensor) -> Tensor:
        if not self.training or not self.config.group_dropout:
            return x
        keep = (
            torch.rand(len(x), 1, N_GROUPS, 1, device=x.device) >= self.config.group_dropout
        ).float()
        keep[keep.sum(2).squeeze(-1).squeeze(-1) == 0] = 1  # never drop every group
        scale = N_GROUPS / keep.sum(2, keepdim=True)
        grouped = x.unflatten(-1, (N_GROUPS, GROUP_CHANNELS))
        return (grouped * keep * scale).flatten(-2)

    def forward(
        self,
        features: Tensor,
        lengths: Tensor,
        context: Tensor | None = None,
        context_mask: Tensor | None = None,
        sessions: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if features.ndim != 3 or features.shape[-1] != N_FEATURES:
            raise ValueError("features must have shape (batch, time, 512)")
        if lengths.shape != (len(features),):
            raise ValueError("lengths must have one entry per trial")
        if torch.any(lengths < 1) or torch.any(lengths > features.shape[1]):
            raise ValueError("feature lengths are outside the padded time dimension")
        config = self.config
        batch, time = features.shape[:2]
        z = self.day_state(batch, context, context_mask, sessions)
        input_mask = time_mask(lengths, time).unsqueeze(-1)
        x = features * input_mask
        if config.dse != "none":
            x = self.adapter(x, z) * input_mask
        x = self._group_dropout(x)
        stride = config.patch_stride
        right = (-time) % stride
        x = nn.functional.pad(x.transpose(1, 2), (config.patch_kernel - stride, right))
        x = self.patch(x).transpose(1, 2)
        out_lengths = output_lengths(lengths, stride)
        mask = time_mask(out_lengths, x.shape[1]).unsqueeze(-1)
        x = self.input_norm(x) * mask
        frames = x.shape[1]
        z_frames = z[:, None].expand(-1, frames, -1)
        outputs: dict[str, Tensor] = {"lengths": out_lengths, "day_state": z}
        if config.backbone == "mgsm":
            if config.router != "off":
                control, _ = self.control(torch.cat([x, z_frames], -1))
                control = control * mask
                route_in = x if config.router == "frame" else torch.cat([x, control, z_frames], -1)
                gates = torch.softmax(self.router(route_in), -1) * N_GROUPS
                x = (x.unflatten(-1, (N_GROUPS, -1)) * gates.unsqueeze(-1)).flatten(-2) * mask
                outputs["gates"] = gates
            else:
                control = torch.tanh(self.control_proxy(x)) * mask
            memory = control
            for index, stage in enumerate(self.stages):
                x, memory, weights = stage(x, memory, z, mask)
                outputs[f"scale_weights_{index}"] = weights
                if index == 0:
                    x = self._intermediate(x, mask, outputs)
        else:
            x = (x + self.day_input(z)[:, None]) * mask
            for index, (layer, norm) in enumerate(zip(self.layers, self.layer_norms, strict=True)):
                hidden, _ = layer(x)
                x = norm(x + self.dropout(hidden)) * mask
                if index == 0:
                    x = self._intermediate(x, mask, outputs)
        x = self.final_norm(x)
        if config.articulatory_head:
            activations = self.articulator(x)
            logits = activations @ self.feature_matrix + self.residual_head(x)
            for tier in articulatory.TIERS:
                outputs[f"tier_{tier}"] = activations @ getattr(self, f"tier_{tier}")
        else:
            logits = self.head(x)
        if config.blank_calibration:
            shift = torch.zeros_like(logits)
            shift[..., BLANK_ID] = self.blank_shift(z)
            logits = logits + shift
        outputs["logits"] = logits
        return outputs

    def _intermediate(self, x: Tensor, mask: Tensor, outputs: dict[str, Tensor]) -> Tensor:
        if not self.config.intermediate_ctc:
            return x
        logits = self.inter_head(self.inter_norm(x))
        outputs["inter_logits"] = logits
        return (x + self.self_condition(torch.softmax(logits, -1))) * mask


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
