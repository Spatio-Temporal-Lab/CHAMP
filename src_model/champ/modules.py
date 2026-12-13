"""Neural building blocks derived from the CHAMP paper equations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

Tensor = torch.Tensor


def _check_grid_sequence(
    value: Tensor,
    *,
    name: str,
    channels: int | None = None,
) -> tuple[int, int, int, int, int]:
    if value.ndim != 5:
        raise ValueError(
            f"{name} must have shape [B,T,H,W,C], got {tuple(value.shape)}"
        )
    batch, steps, height, width, actual_channels = value.shape
    if min(batch, steps, height, width, actual_channels) < 1:
        raise ValueError(f"{name} cannot contain an empty dimension")
    if channels is not None and actual_channels != channels:
        raise ValueError(f"{name} has {actual_channels} channels; expected {channels}")
    return batch, steps, height, width, actual_channels


def _expand_active_mask(mask: Tensor | None, reference: Tensor) -> Tensor:
    """Broadcast a spatial mask to `[B,T,H,W,1]`."""

    batch, steps, height, width, _ = _check_grid_sequence(reference, name="reference")
    if mask is None:
        return reference.new_ones((batch, steps, height, width, 1))

    mask = mask.to(device=reference.device)
    if mask.ndim == 2:
        if tuple(mask.shape) != (height, width):
            raise ValueError(
                f"active mask shape {tuple(mask.shape)} does not match "
                f"{(height, width)}"
            )
        mask = mask.view(1, 1, height, width, 1)
    elif mask.ndim == 3:
        if tuple(mask.shape[-2:]) != (height, width) or mask.shape[0] not in (
            1,
            batch,
        ):
            raise ValueError(
                f"active mask shape {tuple(mask.shape)} is not broadcastable "
                f"to {(batch, steps, height, width)}"
            )
        mask = mask.view(mask.shape[0], 1, height, width, 1)
    elif mask.ndim == 4:
        if any(
            (
                tuple(mask.shape[-2:]) != (height, width),
                mask.shape[0] not in (1, batch),
                mask.shape[1] not in (1, steps),
            )
        ):
            raise ValueError(
                f"active mask shape {tuple(mask.shape)} is not broadcastable "
                f"to {(batch, steps, height, width)}"
            )
        mask = mask.unsqueeze(-1)
    elif mask.ndim == 5:
        if any(
            (
                mask.shape[-1] != 1,
                tuple(mask.shape[-3:-1]) != (height, width),
                mask.shape[0] not in (1, batch),
                mask.shape[1] not in (1, steps),
            )
        ):
            raise ValueError(
                f"active mask shape {tuple(mask.shape)} is not broadcastable "
                f"to {(batch, steps, height, width, 1)}"
            )
    else:
        raise ValueError("active mask must have 2, 3, 4, or 5 dimensions")

    return (mask > 0).to(dtype=reference.dtype).expand(batch, steps, height, width, 1)


class MaskInformedEncoder(nn.Module):
    """Source-specific spatial encoder implementing `CNN(U * B)`."""

    def __init__(self, in_channels: int, embed_dim: int = 128) -> None:
        super().__init__()
        if in_channels < 1 or embed_dim < 1:
            raise ValueError("in_channels and embed_dim must be positive")
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.encoder = nn.Sequential(
            nn.Conv2d(
                self.in_channels,
                self.embed_dim,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
        )

    def forward(self, values: Tensor, observed_mask: Tensor) -> Tensor:
        batch, steps, height, width, _ = _check_grid_sequence(
            values, name="values", channels=self.in_channels
        )
        if observed_mask.shape != values.shape:
            raise ValueError("observed_mask must have exactly the same shape as values")
        observed = observed_mask.to(device=values.device) > 0
        masked = torch.where(observed, values, torch.zeros_like(values))
        flat = masked.reshape(batch * steps, height, width, self.in_channels)
        encoded = self.encoder(flat.permute(0, 3, 1, 2))
        return encoded.permute(0, 2, 3, 1).reshape(
            batch, steps, height, width, self.embed_dim
        )


class SourceTemporalEncoder(nn.Module):
    """Independent per-cell LSTM used by one source stream."""

    def __init__(self, input_dim: int = 128, hidden_dim: int = 32) -> None:
        super().__init__()
        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("input_dim and hidden_dim must be positive")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            batch_first=True,
        )

    def forward(self, encoded: Tensor) -> Tensor:
        batch, steps, height, width, _ = _check_grid_sequence(
            encoded, name="encoded", channels=self.input_dim
        )
        cells = encoded.permute(0, 2, 3, 1, 4).reshape(
            batch * height * width, steps, self.input_dim
        )
        hidden, _ = self.lstm(cells)
        return hidden.reshape(batch, height, width, steps, self.hidden_dim).permute(
            0, 3, 1, 2, 4
        )


class CrossSourceAdaptiveFusion(nn.Module):
    """CAFE with a source vector shared by all cells at each time step."""

    def __init__(
        self,
        source_names: Sequence[str] = ("clinical", "weather", "poi"),
        hidden_dim: int = 32,
        output_dim: int | None = None,
        ff_dim: int | None = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        names = tuple(source_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("source_names must be non-empty and unique")
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.source_names = names
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim or hidden_dim)
        feedforward_dim = int(ff_dim or max(self.hidden_dim, self.output_dim) * 2)
        if self.output_dim < 1 or feedforward_dim < 1:
            raise ValueError("output_dim and ff_dim must be positive")

        self.attention = nn.Linear(len(names) * self.hidden_dim, len(names))
        self.feedforward = nn.Sequential(
            nn.Linear(self.hidden_dim, feedforward_dim),
            nn.ReLU(),
            nn.Linear(feedforward_dim, self.output_dim),
        )
        self.normalization = nn.LayerNorm(self.output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        source_states: Mapping[str, Tensor],
        active_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        unknown = set(source_states).difference(self.source_names)
        if unknown:
            raise ValueError(f"Unknown source states: {sorted(unknown)}")
        if not source_states:
            raise ValueError("At least one source state is required")

        reference = next(iter(source_states.values()))
        batch, steps, height, width, _ = _check_grid_sequence(
            reference, name="source state", channels=self.hidden_dim
        )
        mask = _expand_active_mask(active_mask, reference)
        denominator = mask.sum(dim=(2, 3))
        if torch.any(denominator <= 0):
            raise ValueError("Every sample and time step needs an active grid cell")

        states: list[Tensor] = []
        pooled: list[Tensor] = []
        enabled: list[bool] = []
        for source in self.source_names:
            state = source_states.get(source)
            if state is None:
                state = torch.zeros_like(reference)
                enabled.append(False)
            else:
                _check_grid_sequence(
                    state, name=f"{source} state", channels=self.hidden_dim
                )
                if state.shape != reference.shape:
                    raise ValueError("All source states must have the same shape")
                if state.device != reference.device or state.dtype != reference.dtype:
                    raise ValueError(
                        "All source states must share the same dtype and device"
                    )
                enabled.append(True)
            states.append(state)
            pooled.append((state * mask).sum(dim=(2, 3)) / denominator)

        joint = torch.cat(pooled, dim=-1)
        logits = self.attention(joint)
        enabled_tensor = torch.tensor(
            enabled, dtype=torch.bool, device=logits.device
        ).view(1, 1, -1)
        logits = logits.masked_fill(~enabled_tensor, -torch.inf)
        attention = torch.softmax(logits, dim=-1)

        fused = torch.zeros_like(reference)
        for index, state in enumerate(states):
            fused = fused + attention[..., index].view(batch, steps, 1, 1, 1) * state
        fused = self.feedforward(fused)
        fused = self.dropout(self.normalization(fused))
        return fused, attention


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        if channels < 1 or reduction < 1:
            raise ValueError("channels and reduction must be positive")
        reduced = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.scale = nn.Sequential(
            nn.Conv2d(channels, reduced, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(reduced, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, value: Tensor) -> Tensor:
        return value * self.scale(self.pool(value))


def historical_event_union_mask(
    clinical_history: Tensor,
    active_mask: Tensor | None = None,
    *,
    temporal_radius: int = 1,
    spatial_radius: int = 1,
    clinical_channel: int = 0,
) -> Tensor:
    """Create event-centered windows using historical clinical inputs only."""

    if temporal_radius < 0 or spatial_radius < 0:
        raise ValueError("event radii must be non-negative")
    if clinical_history.ndim == 4:
        clinical_history = clinical_history.unsqueeze(-1)
    batch, steps, height, width, channels = _check_grid_sequence(
        clinical_history, name="clinical_history"
    )
    if not 0 <= clinical_channel < channels:
        raise ValueError("clinical_channel is out of range")

    active = _expand_active_mask(active_mask, clinical_history) > 0
    events = clinical_history[..., clinical_channel : clinical_channel + 1] > 0
    events = events & active
    event_volume = events.permute(0, 4, 1, 2, 3).to(dtype=torch.float32)
    union = F.max_pool3d(
        event_volume,
        kernel_size=(
            2 * temporal_radius + 1,
            2 * spatial_radius + 1,
            2 * spatial_radius + 1,
        ),
        stride=1,
        padding=(temporal_radius, spatial_radius, spatial_radius),
    )
    union = union.permute(0, 2, 3, 4, 1) > 0

    has_event = events.reshape(batch, -1).any(dim=1).view(batch, 1, 1, 1, 1)
    fallback = active.expand(batch, steps, height, width, 1)
    return torch.where(has_event, union & active, fallback)


def event_guided_count_calibration(
    event_logits: Tensor,
    raw_count: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """ECC: sigmoid event probability gates a positive count intensity."""

    if event_logits.shape != raw_count.shape:
        raise ValueError("event_logits and raw_count must have the same shape")
    event_probability = torch.sigmoid(event_logits)
    count_intensity = F.softplus(raw_count)
    return (
        event_probability,
        count_intensity,
        event_probability * count_intensity,
    )


@dataclass
class EPMOutput:
    fine_count: Tensor
    event_logits: Tensor
    event_probability: Tensor
    raw_count: Tensor
    count_intensity: Tensor
    event_mask: Tensor
    window_mask: Tensor
    hidden: Tensor

    @property
    def prediction(self) -> Tensor:
        return self.fine_count

    @property
    def event_prob(self) -> Tensor:
        return self.event_probability


class EventAwarePredictionModel(nn.Module):
    """Event-aware mask, lightweight CNN-GRU, and ECC prediction heads."""

    def __init__(
        self,
        fusion_dim: int,
        event_hidden: int = 48,
        *,
        horizon: int = 1,
        temporal_radius: int = 1,
        spatial_radius: int = 1,
        dropout: float = 0.3,
        se_reduction: int = 4,
    ) -> None:
        super().__init__()
        if fusion_dim < 1 or event_hidden < 1 or horizon < 1:
            raise ValueError("fusion_dim, event_hidden, and horizon must be positive")
        if temporal_radius < 0 or spatial_radius < 0:
            raise ValueError("event radii must be non-negative")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.fusion_dim = int(fusion_dim)
        self.event_hidden = int(event_hidden)
        self.horizon = int(horizon)
        self.temporal_radius = int(temporal_radius)
        self.spatial_radius = int(spatial_radius)

        self.mask_generator = nn.Conv2d(self.fusion_dim, 1, kernel_size=3, padding=1)
        self.depthwise = nn.Conv2d(
            self.fusion_dim,
            self.fusion_dim,
            kernel_size=3,
            padding=1,
            groups=self.fusion_dim,
        )
        self.pointwise = nn.Conv2d(self.fusion_dim, self.event_hidden, kernel_size=1)
        self.activation = nn.ReLU6()
        self.squeeze_excitation = SqueezeExcitation(
            self.event_hidden, reduction=se_reduction
        )
        self.temporal_encoder = nn.GRU(
            input_size=self.event_hidden,
            hidden_size=self.event_hidden,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.event_head = nn.Linear(self.event_hidden, self.horizon)
        self.count_head = nn.Linear(self.event_hidden, self.horizon)

    def forward(
        self,
        fused_history: Tensor,
        clinical_history: Tensor,
        active_mask: Tensor | None = None,
    ) -> EPMOutput:
        batch, steps, height, width, _ = _check_grid_sequence(
            fused_history, name="fused_history", channels=self.fusion_dim
        )
        if clinical_history.ndim == 4:
            clinical_history = clinical_history.unsqueeze(-1)
        clinical_shape = _check_grid_sequence(clinical_history, name="clinical_history")
        if clinical_shape[:4] != (batch, steps, height, width):
            raise ValueError("clinical_history must match fused_history in B,T,H,W")

        active = _expand_active_mask(active_mask, fused_history)
        window_mask = historical_event_union_mask(
            clinical_history,
            active_mask,
            temporal_radius=self.temporal_radius,
            spatial_radius=self.spatial_radius,
        )

        flat_fused = fused_history.reshape(
            batch * steps, height, width, self.fusion_dim
        ).permute(0, 3, 1, 2)
        learned_mask = torch.sigmoid(self.mask_generator(flat_fused))
        learned_mask = learned_mask.permute(0, 2, 3, 1).reshape(
            batch, steps, height, width, 1
        )
        event_mask = learned_mask * window_mask.to(learned_mask.dtype) * active

        focused = fused_history * event_mask
        flat_focused = focused.reshape(
            batch * steps, height, width, self.fusion_dim
        ).permute(0, 3, 1, 2)
        spatial = self.depthwise(flat_focused)
        spatial = self.activation(self.pointwise(spatial))
        spatial = self.squeeze_excitation(spatial)
        spatial = spatial.permute(0, 2, 3, 1).reshape(
            batch, steps, height, width, self.event_hidden
        )

        cell_sequences = spatial.permute(0, 2, 3, 1, 4).reshape(
            batch * height * width, steps, self.event_hidden
        )
        temporal, _ = self.temporal_encoder(cell_sequences)
        hidden = self.dropout(temporal[:, -1])
        hidden_grid = hidden.reshape(batch, height, width, self.event_hidden)

        event_logits = (
            self.event_head(hidden)
            .reshape(batch, height, width, self.horizon)
            .permute(0, 3, 1, 2)
        )
        raw_count = (
            self.count_head(hidden)
            .reshape(batch, height, width, self.horizon)
            .permute(0, 3, 1, 2)
        )
        event_probability, count_intensity, fine_count = event_guided_count_calibration(
            event_logits, raw_count
        )
        return EPMOutput(
            fine_count=fine_count,
            event_logits=event_logits,
            event_probability=event_probability,
            raw_count=raw_count,
            count_intensity=count_intensity,
            event_mask=event_mask,
            window_mask=window_mask,
            hidden=hidden_grid,
        )


MIE = MaskInformedEncoder
STE = SourceTemporalEncoder
CAFE = CrossSourceAdaptiveFusion
EPM = EventAwarePredictionModel

__all__ = [
    "CAFE",
    "EPM",
    "EPMOutput",
    "MIE",
    "STE",
    "CrossSourceAdaptiveFusion",
    "EventAwarePredictionModel",
    "MaskInformedEncoder",
    "SourceTemporalEncoder",
    "event_guided_count_calibration",
    "historical_event_union_mask",
]
