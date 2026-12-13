from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import ChampConfig
from .drm import DRMOutput, DynamicRegressionModel
from .modules import (
    CrossSourceAdaptiveFusion,
    EPMOutput,
    EventAwarePredictionModel,
    MaskInformedEncoder,
    SourceTemporalEncoder,
)


SOURCE_NAMES = ("clinical", "weather", "poi")


def hierarchy_factor(space_scale: str, coarse_space_scale: str = "20000") -> int:
    """Return the paper's immediate parent factor for one spatial scale."""
    mapping = {
        "1000": 2,
        "2000": 2,
        "4000": 5,
        "20000": 1,
    }
    scale = str(space_scale)
    if str(coarse_space_scale) != "20000":
        raise ValueError("The independent CHAMP v1 hierarchy uses 20000m as its root")
    if scale not in mapping:
        raise ValueError(f"Unsupported CHAMP spatial scale: {space_scale!r}")
    return mapping[scale]


def _spatial_mask(
    active_mask: Tensor,
    *,
    batch: int,
    steps: int,
    height: int,
    width: int,
    channels: int,
    reference: Tensor,
) -> Tensor:
    mask = active_mask.to(device=reference.device)
    if mask.ndim == 2:
        mask = mask.view(1, 1, height, width, 1)
    elif mask.ndim == 3 and mask.shape[0] in (1, batch):
        mask = mask.view(mask.shape[0], 1, height, width, 1)
    elif mask.ndim == 4:
        mask = mask.unsqueeze(-1)
    if mask.ndim != 5:
        raise ValueError("active_mask must have shape [H,W], [B,H,W], or [B,T,H,W]")
    expected = (batch, steps, height, width, 1)
    if any(actual not in (1, wanted) for actual, wanted in zip(mask.shape, expected)):
        raise ValueError(
            f"active_mask shape {tuple(mask.shape)} cannot broadcast to {expected}"
        )
    return (mask > 0).to(reference.dtype).expand(batch, steps, height, width, channels)


@dataclass
class ChampOutput:
    """Auditable outputs from all enabled CHAMP branches."""

    prediction: Tensor
    fine_count: Tensor
    coarse_count: Tensor | None
    event_logits: Tensor | None
    event_probability: Tensor | None
    raw_count: Tensor
    count_intensity: Tensor
    source_attention: Tensor
    drm_weights: Tensor | None
    candidate_predictions: Tensor | None
    event_mask: Tensor
    window_mask: Tensor
    drm_regularization: Tensor
    fused_history: Tensor


class CHAMP(nn.Module):
    """Independent implementation of the architecture specified in CHAMP.pdf."""

    active_mask: Tensor

    def __init__(
        self,
        *,
        clinical_channels: int,
        weather_channels: int,
        poi_channels: int,
        active_mask: Tensor,
        space_scale: str,
        horizon: int = 1,
        config: ChampConfig | None = None,
    ) -> None:
        super().__init__()
        if horizon != 1:
            raise ValueError(
                "CHAMP.pdf defines next-step prediction; this reproduction "
                "supports horizon=1"
            )
        if min(clinical_channels, weather_channels, poi_channels) < 1:
            raise ValueError("All three source channel counts must be positive")
        self.config = config or ChampConfig()
        self.flags = self.config.effective_flags()
        self.horizon = int(horizon)
        self.space_scale = str(space_scale)
        self.pool_factor = hierarchy_factor(self.space_scale)
        active = torch.as_tensor(active_mask, dtype=torch.float32)
        if active.ndim != 2 or not torch.any(active > 0):
            raise ValueError("active_mask must be a non-empty [H,W] tensor")
        self.register_buffer("active_mask", (active > 0).to(torch.float32))

        channels = {
            "clinical": int(clinical_channels),
            "weather": int(weather_channels),
            "poi": int(poi_channels),
        }
        enabled_sources = [
            source
            for source, enabled in (
                ("clinical", self.flags["use_clinical"]),
                ("weather", self.flags["use_weather"]),
                ("poi", self.flags["use_poi"]),
            )
            if enabled
        ]
        self.spatial_encoders = nn.ModuleDict(
            {
                source: MaskInformedEncoder(
                    in_channels=channels[source],
                    embed_dim=self.config.embed_dim,
                )
                for source in enabled_sources
            }
        )
        self.temporal_encoders = nn.ModuleDict(
            {
                source: SourceTemporalEncoder(
                    input_dim=self.config.embed_dim,
                    hidden_dim=self.config.source_hidden,
                )
                for source in enabled_sources
            }
        )
        self.fusion: CrossSourceAdaptiveFusion | None
        if self.flags["use_fusion"]:
            self.fusion = CrossSourceAdaptiveFusion(
                source_names=SOURCE_NAMES,
                hidden_dim=self.config.source_hidden,
                output_dim=self.config.source_hidden,
                dropout=self.config.dropout,
            )
        else:
            self.fusion = None
        self.event_model: EventAwarePredictionModel | None
        self.plain_count_head: nn.Linear | None
        if self.flags["use_epm"]:
            self.event_model = EventAwarePredictionModel(
                fusion_dim=self.config.source_hidden,
                event_hidden=self.config.event_hidden,
                horizon=self.horizon,
                temporal_radius=self.config.temporal_radius,
                spatial_radius=self.config.spatial_radius,
                dropout=self.config.dropout,
            )
            self.plain_count_head = None
        else:
            self.event_model = None
            self.plain_count_head = nn.Linear(self.config.source_hidden, self.horizon)
        self.regression_model: DynamicRegressionModel | None
        if self.flags["use_hierarchy"]:
            self.regression_model = DynamicRegressionModel(
                feature_dim=self.config.source_hidden,
                hidden_dim=max(16, self.config.source_hidden),
                pool_factor=self.pool_factor,
                pool_enabled=self.flags["use_regression_pool"],
            )
        else:
            self.regression_model = None

    def _source_states(
        self,
        *,
        clinical: Tensor,
        weather: Tensor,
        poi: Tensor,
        weather_observed_mask: Tensor | None,
    ) -> Mapping[str, Tensor]:
        batch, steps, height, width, _ = clinical.shape
        active_clinical = _spatial_mask(
            self.active_mask,
            batch=batch,
            steps=steps,
            height=height,
            width=width,
            channels=clinical.shape[-1],
            reference=clinical,
        )
        states: dict[str, Tensor] = {}
        clinical_encoded = self.spatial_encoders["clinical"](clinical, active_clinical)
        states["clinical"] = self.temporal_encoders["clinical"](clinical_encoded)

        if self.flags["use_weather"]:
            active_weather = _spatial_mask(
                self.active_mask,
                batch=batch,
                steps=steps,
                height=height,
                width=width,
                channels=weather.shape[-1],
                reference=weather,
            )
            if weather_observed_mask is not None:
                if weather_observed_mask.shape != weather.shape:
                    raise ValueError(
                        "weather_observed_mask must have the same shape as weather"
                    )
                active_weather = active_weather * (
                    weather_observed_mask.to(weather.device) > 0
                ).to(weather.dtype)
            weather_encoded = self.spatial_encoders["weather"](weather, active_weather)
            states["weather"] = self.temporal_encoders["weather"](weather_encoded)

        if self.flags["use_poi"]:
            active_poi = _spatial_mask(
                self.active_mask,
                batch=batch,
                steps=steps,
                height=height,
                width=width,
                channels=poi.shape[-1],
                reference=poi,
            )
            poi_encoded = self.spatial_encoders["poi"](poi, active_poi)
            states["poi"] = self.temporal_encoders["poi"](poi_encoded)
        return states

    def _fuse(
        self,
        states: Mapping[str, Tensor],
    ) -> tuple[Tensor, Tensor]:
        clinical_state = states["clinical"]
        batch, steps = clinical_state.shape[:2]
        if not self.flags["use_fusion"]:
            attention = clinical_state.new_zeros((batch, steps, len(SOURCE_NAMES)))
            enabled_indices = [
                index for index, source in enumerate(SOURCE_NAMES) if source in states
            ]
            weight = 1.0 / len(enabled_indices)
            fused = torch.zeros_like(clinical_state)
            for index in enabled_indices:
                source = SOURCE_NAMES[index]
                fused = fused + weight * states[source]
                attention[..., index] = weight
            return fused, attention
        assert self.fusion is not None
        return self.fusion(states, self.active_mask)

    def _fine_branch(
        self,
        fused: Tensor,
        clinical: Tensor,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor, Tensor, Tensor, Tensor]:
        batch, _, height, width, _ = fused.shape
        if self.flags["use_epm"]:
            assert self.event_model is not None
            output: EPMOutput = self.event_model(
                fused,
                clinical,
                self.active_mask,
            )
            fine_count = output.fine_count
            event_logits = output.event_logits
            event_probability = output.event_probability
            raw_count = output.raw_count
            count_intensity = output.count_intensity
            event_mask = output.event_mask
            window_mask = output.window_mask
        else:
            assert self.plain_count_head is not None
            last = fused[:, -1]
            raw_count = self.plain_count_head(last).permute(0, 3, 1, 2)
            count_intensity = F.softplus(raw_count)
            fine_count = count_intensity
            event_logits = None
            event_probability = None
            event_mask = fused.new_ones((batch, fused.shape[1], height, width, 1))
            window_mask = event_mask > 0

        active = self.active_mask.to(fine_count.device, fine_count.dtype)
        fine_count = fine_count * active.view(1, 1, height, width)
        count_intensity = count_intensity * active.view(1, 1, height, width)
        return (
            fine_count,
            event_logits,
            event_probability,
            raw_count,
            count_intensity,
            event_mask,
            window_mask,
        )

    def forward(
        self,
        *,
        clinical: Tensor,
        weather: Tensor,
        poi: Tensor,
        weather_observed_mask: Tensor | None = None,
    ) -> ChampOutput:
        if clinical.ndim != 5 or weather.ndim != 5 or poi.ndim != 5:
            raise ValueError("All CHAMP sources must have shape [B,T,H,W,C]")
        if (
            clinical.shape[:4] != weather.shape[:4]
            or clinical.shape[:4] != poi.shape[:4]
        ):
            raise ValueError("All CHAMP sources must share B,T,H,W dimensions")
        if tuple(clinical.shape[2:4]) != tuple(self.active_mask.shape):
            raise ValueError("Input spatial shape must match active_mask")

        states = self._source_states(
            clinical=clinical,
            weather=weather,
            poi=poi,
            weather_observed_mask=weather_observed_mask,
        )
        fused, source_attention = self._fuse(states)
        (
            fine_count,
            event_logits,
            event_probability,
            raw_count,
            count_intensity,
            event_mask,
            window_mask,
        ) = self._fine_branch(fused, clinical)

        regression_model = self.regression_model
        drm_output: DRMOutput | None
        if regression_model is not None:
            resolved_drm = regression_model(
                fused,
                self.active_mask,
            )
            drm_output = resolved_drm
            coarse_count = resolved_drm.coarse_count.unsqueeze(1)
        else:
            drm_output = None
            coarse_count = None

        prediction = fine_count
        if self.pool_factor == 1 and coarse_count is not None:
            prediction = coarse_count
        zero = fine_count.sum() * 0.0
        return ChampOutput(
            prediction=prediction,
            fine_count=fine_count,
            coarse_count=coarse_count,
            event_logits=event_logits,
            event_probability=event_probability,
            raw_count=raw_count,
            count_intensity=count_intensity,
            source_attention=source_attention,
            drm_weights=None if drm_output is None else drm_output.selector_weights,
            candidate_predictions=(
                None if drm_output is None else drm_output.candidate_predictions
            ),
            event_mask=event_mask,
            window_mask=window_mask,
            drm_regularization=(
                zero if drm_output is None else drm_output.regularization
            ),
            fused_history=fused,
        )


__all__ = [
    "CHAMP",
    "SOURCE_NAMES",
    "ChampOutput",
    "hierarchy_factor",
]
