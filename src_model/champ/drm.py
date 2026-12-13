"""Differentiable dynamic regression for coarse count prediction.

The module deliberately uses neural surrogates for classical regressors.  This
keeps the complete candidate pool trainable end-to-end with the CHAMP encoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Mapping, Optional, Type, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def smooth_hinge(value: Tensor, beta: float = 1.0) -> Tensor:
    """Smooth, non-negative approximation of ``max(0, value)``."""

    if beta <= 0:
        raise ValueError("beta must be positive")
    return F.softplus(value, beta=beta)


class _Expert(nn.Module):
    """Common interface for a differentiable scalar regression expert."""

    def regularization(self) -> Tensor:
        parameter = next(self.parameters())
        return parameter.new_zeros(())


class LinearExpert(_Expert):
    """Ordinary linear-regression surrogate."""

    def __init__(self, feature_dim: int, regularization_strength: float) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, 1)

    def forward(self, features: Tensor) -> Tensor:
        return self.linear(features)


class RidgeExpert(_Expert):
    """Linear expert with an L2 (ridge) parameter penalty."""

    def __init__(self, feature_dim: int, regularization_strength: float) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, 1)
        self.strength = regularization_strength

    def forward(self, features: Tensor) -> Tensor:
        return self.linear(features)

    def regularization(self) -> Tensor:
        return self.strength * self.linear.weight.square().mean()


class LassoExpert(_Expert):
    """Linear expert with a smooth L1 (lasso) parameter penalty."""

    def __init__(self, feature_dim: int, regularization_strength: float) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, 1)
        self.strength = regularization_strength

    def forward(self, features: Tensor) -> Tensor:
        return self.linear(features)

    def regularization(self) -> Tensor:
        smooth_abs = torch.sqrt(self.linear.weight.square() + 1e-12)
        return self.strength * smooth_abs.mean()


class DecisionTreeExpert(_Expert):
    """A differentiable decision stump with a sigmoid split."""

    def __init__(self, feature_dim: int, regularization_strength: float) -> None:
        super().__init__()
        self.split = nn.Linear(feature_dim, 1)
        self.leaf_values = nn.Parameter(torch.empty(2))
        nn.init.normal_(self.leaf_values, std=0.1)

    def forward(self, features: Tensor) -> Tensor:
        gate = torch.sigmoid(self.split(features))
        return (1.0 - gate) * self.leaf_values[0] + gate * self.leaf_values[1]


class RandomForestExpert(_Expert):
    """An average of several independently learned soft decision stumps."""

    def __init__(
        self,
        feature_dim: int,
        regularization_strength: float,
        number_of_trees: int = 5,
    ) -> None:
        super().__init__()
        self.splits = nn.Linear(feature_dim, number_of_trees)
        self.leaf_values = nn.Parameter(torch.empty(number_of_trees, 2))
        nn.init.normal_(self.leaf_values, std=0.1)

    def forward(self, features: Tensor) -> Tensor:
        gates = torch.sigmoid(self.splits(features))
        tree_outputs = (1.0 - gates) * self.leaf_values[
            :, 0
        ] + gates * self.leaf_values[:, 1]
        return tree_outputs.mean(dim=-1, keepdim=True)


class GradientBoostingExpert(_Expert):
    """An additive sequence of bounded differentiable weak learners."""

    def __init__(
        self,
        feature_dim: int,
        regularization_strength: float,
        number_of_stages: int = 4,
        learning_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(feature_dim, 1)
        self.stages = nn.Linear(feature_dim, number_of_stages)
        self.learning_rate = learning_rate

    def forward(self, features: Tensor) -> Tensor:
        increments = torch.tanh(self.stages(features)).sum(dim=-1, keepdim=True)
        return self.base(features) + self.learning_rate * increments


class ElasticNetExpert(_Expert):
    """Linear expert with combined smooth L1 and L2 penalties."""

    def __init__(self, feature_dim: int, regularization_strength: float) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, 1)
        self.strength = regularization_strength

    def forward(self, features: Tensor) -> Tensor:
        return self.linear(features)

    def regularization(self) -> Tensor:
        weight = self.linear.weight
        smooth_l1 = torch.sqrt(weight.square() + 1e-12).mean()
        l2 = weight.square().mean()
        return self.strength * 0.5 * (smooth_l1 + l2)


class AdaBoostExpert(_Expert):
    """A learned convex combination of bounded weak regressors."""

    def __init__(
        self,
        feature_dim: int,
        regularization_strength: float,
        number_of_learners: int = 4,
    ) -> None:
        super().__init__()
        self.learners = nn.Linear(feature_dim, number_of_learners)
        self.learner_logits = nn.Parameter(torch.zeros(number_of_learners))

    def forward(self, features: Tensor) -> Tensor:
        weak_predictions = torch.tanh(self.learners(features))
        weights = torch.softmax(self.learner_logits, dim=0)
        return (weak_predictions * weights).sum(dim=-1, keepdim=True)


class SVRExpert(_Expert):
    """Linear support-vector-regression surrogate with an L2 penalty."""

    def __init__(self, feature_dim: int, regularization_strength: float) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, 1)
        self.strength = regularization_strength

    def forward(self, features: Tensor) -> Tensor:
        return self.linear(features)

    def regularization(self) -> Tensor:
        return 0.5 * self.strength * self.linear.weight.square().mean()


class KNNExpert(_Expert):
    """Soft k-nearest-neighbour regression over learned prototypes."""

    def __init__(
        self,
        feature_dim: int,
        regularization_strength: float,
        number_of_neighbours: int = 6,
    ) -> None:
        super().__init__()
        self.prototypes = nn.Parameter(torch.empty(number_of_neighbours, feature_dim))
        self.prototype_values = nn.Parameter(torch.empty(number_of_neighbours, 1))
        self.log_temperature = nn.Parameter(torch.zeros(()))
        nn.init.normal_(self.prototypes, std=feature_dim**-0.5)
        nn.init.normal_(self.prototype_values, std=0.1)

    def forward(self, features: Tensor) -> Tensor:
        squared_distance = (
            (features.unsqueeze(-2) - self.prototypes).square().mean(dim=-1)
        )
        temperature = self.log_temperature.exp().clamp_min(1e-4)
        neighbour_weights = torch.softmax(-squared_distance / temperature, dim=-1)
        return neighbour_weights @ self.prototype_values


EXPERT_REGISTRY: Final[Mapping[str, Type[_Expert]]] = {
    "linear": LinearExpert,
    "ridge": RidgeExpert,
    "lasso": LassoExpert,
    "decision_tree": DecisionTreeExpert,
    "random_forest": RandomForestExpert,
    "gradient_boosting": GradientBoostingExpert,
    "elastic_net": ElasticNetExpert,
    "ada_boost": AdaBoostExpert,
    "svr": SVRExpert,
    "knn": KNNExpert,
}
EXPERT_NAMES: Final[tuple[str, ...]] = tuple(EXPERT_REGISTRY)


@dataclass
class DRMOutput:
    """Outputs of :class:`DynamicRegressionModel`."""

    coarse_count: Tensor
    candidate_predictions: Optional[Tensor]
    selector_weights: Optional[Tensor]
    regularization: Tensor


def stack_candidate_predictions(
    candidate_predictions: Tensor,
    selector_weights: Tensor,
) -> Tensor:
    """Stack candidate counts with global weights.

    ``selector_weights`` may be ``[B, K]`` or a history ``[B, T, K]``.  In
    the latter case the last time step is used.
    """

    if candidate_predictions.ndim == 1:
        candidate_predictions = candidate_predictions.unsqueeze(0)
    if selector_weights.ndim == 1:
        selector_weights = selector_weights.unsqueeze(0)
    if selector_weights.ndim == 3:
        selector_weights = selector_weights[:, -1]
    if candidate_predictions.ndim < 2 or selector_weights.ndim != 2:
        raise ValueError(
            "candidates must end in K and weights must have shape [B,K] or [B,T,K]"
        )
    if (
        candidate_predictions.shape[0] != selector_weights.shape[0]
        or candidate_predictions.shape[-1] != selector_weights.shape[-1]
    ):
        raise ValueError("candidate and selector batch/expert dimensions must match")
    view_shape = (
        selector_weights.shape[0],
        *((1,) * (candidate_predictions.ndim - 2)),
        selector_weights.shape[-1],
    )
    return (candidate_predictions * selector_weights.view(view_shape)).sum(dim=-1)


def _canonical_active_mask(z: Tensor, active_mask: Optional[Tensor]) -> Tensor:
    batch, time, height, width, _ = z.shape
    if active_mask is None:
        return z.new_ones((batch, time, height, width))

    mask = active_mask.to(device=z.device, dtype=z.dtype)
    if mask.ndim == 5 and mask.shape[-1] == 1:
        mask = mask.squeeze(-1)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        if mask.shape[0] in (1, batch):
            mask = mask.unsqueeze(1)
        elif mask.shape[0] == time:
            mask = mask.unsqueeze(0)
        else:
            raise ValueError("rank-3 active_mask must begin with B or T")
    if mask.ndim != 4:
        raise ValueError("active_mask must be [H,W], [B,H,W], or [B,T,H,W]")

    expected = (batch, time, height, width)
    if any(got not in (1, want) for got, want in zip(mask.shape, expected)):
        raise ValueError(
            f"active_mask shape {tuple(mask.shape)} cannot broadcast to {expected}"
        )
    mask = mask.expand(expected)
    mask = torch.where(torch.isfinite(mask), mask, torch.zeros_like(mask))
    return mask.clamp_min(0.0)


def masked_mean_pool(
    z: Tensor,
    active_mask: Tensor,
    factor: int,
) -> tuple[Tensor, Tensor]:
    """Pool spatial ``factor x factor`` cells using only active positions.

    The right and bottom edges are mask-aware zero padded when necessary, so
    the returned coarse grid uses ceiling division.
    """

    batch, time, height, width, feature_dim = z.shape
    if isinstance(factor, bool) or not isinstance(factor, int) or factor <= 0:
        raise ValueError("factor must be a positive integer")
    pad_height = (-height) % factor
    pad_width = (-width) % factor
    if pad_height or pad_width:
        z = F.pad(z, (0, 0, 0, pad_width, 0, pad_height))
        active_mask = F.pad(active_mask, (0, pad_width, 0, pad_height))
    coarse_height = (height + pad_height) // factor
    coarse_width = (width + pad_width) // factor
    grouped_z = z.reshape(
        batch, time, coarse_height, factor, coarse_width, factor, feature_dim
    )
    grouped_mask = active_mask.reshape(
        batch, time, coarse_height, factor, coarse_width, factor, 1
    )
    numerator = (grouped_z * grouped_mask).sum(dim=(3, 5))
    denominator = grouped_mask.sum(dim=(3, 5))
    pooled = numerator / denominator.clamp_min(torch.finfo(z.dtype).eps)
    return pooled, denominator.squeeze(-1)


class DynamicRegressionModel(nn.Module):
    """Ten-expert differentiable regression pool with a temporal selector."""

    def __init__(
        self,
        feature_dim: Optional[int] = None,
        *,
        input_dim: Optional[int] = None,
        d_model: Optional[int] = None,
        hidden_dim: int = 32,
        pool_factor: int = 1,
        pooling_factor: Optional[int] = None,
        pool_enabled: bool = True,
        use_regression_pool: Optional[bool] = None,
        regularization_strength: float = 1e-4,
    ) -> None:
        super().__init__()
        dimensions = [
            dim for dim in (feature_dim, input_dim, d_model) if dim is not None
        ]
        if not dimensions or len(set(dimensions)) != 1:
            raise ValueError("provide one consistent positive feature dimension")
        resolved_feature_dim = dimensions[0]
        if resolved_feature_dim <= 0 or hidden_dim <= 0:
            raise ValueError("feature_dim and hidden_dim must be positive")
        if pooling_factor is not None:
            if pool_factor != 1 and pool_factor != pooling_factor:
                raise ValueError("pool_factor and pooling_factor disagree")
            pool_factor = pooling_factor
        if (
            isinstance(pool_factor, bool)
            or not isinstance(pool_factor, int)
            or pool_factor <= 0
        ):
            raise ValueError("pool_factor must be a positive integer")
        if regularization_strength < 0:
            raise ValueError("regularization_strength must be non-negative")
        if use_regression_pool is not None:
            pool_enabled = use_regression_pool

        self.feature_dim = resolved_feature_dim
        self.pool_factor = pool_factor
        self.pool_enabled = bool(pool_enabled)

        if self.pool_enabled:
            self.experts = nn.ModuleDict(
                {
                    name: expert_class(
                        resolved_feature_dim,
                        regularization_strength,
                    )
                    for name, expert_class in EXPERT_REGISTRY.items()
                }
            )
            self.selector: Optional[nn.Module] = nn.Sequential(
                nn.Linear(resolved_feature_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, len(EXPERT_NAMES)),
            )
            self.basic_head: Optional[nn.Linear] = None
        else:
            self.experts = nn.ModuleDict()
            self.selector = None
            self.basic_head = nn.Linear(resolved_feature_dim, 1)

    @classmethod
    def from_config(
        cls,
        config: object,
        *,
        pool_factor: int = 1,
        hidden_dim: int = 32,
        regularization_strength: float = 1e-4,
    ) -> "DynamicRegressionModel":
        """Construct from a CHAMP-like config without importing its module."""

        feature_dim = getattr(config, "embed_dim")
        flags_method = getattr(config, "effective_flags", None)
        flags = flags_method() if callable(flags_method) else {}
        pool_enabled = bool(flags.get("use_regression_pool", True))
        return cls(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            pool_factor=pool_factor,
            pool_enabled=pool_enabled,
            regularization_strength=regularization_strength,
        )

    @staticmethod
    def stack_candidates(
        candidate_predictions: Tensor,
        selector_weights: Tensor,
    ) -> Tensor:
        return stack_candidate_predictions(candidate_predictions, selector_weights)

    def forward(
        self,
        z: Tensor,
        active_mask: Optional[Tensor] = None,
    ) -> DRMOutput:
        if z.ndim != 5:
            raise ValueError("z must have shape [B,T,H,W,D]")
        if z.shape[1] == 0:
            raise ValueError("z must contain at least one time step")
        if z.shape[-1] != self.feature_dim:
            raise ValueError(
                f"expected feature dimension {self.feature_dim}, got {z.shape[-1]}"
            )
        if not z.is_floating_point():
            raise TypeError("z must be a floating-point tensor")

        mask = _canonical_active_mask(z, active_mask)
        pooled, pooled_mass = masked_mean_pool(z, mask, self.pool_factor)
        pooled_last = pooled[:, -1]
        coarse_active = pooled_mass[:, -1] > 0

        if not self.pool_enabled:
            assert self.basic_head is not None
            prediction = smooth_hinge(self.basic_head(pooled_last)).squeeze(-1)
            prediction = prediction * coarse_active.to(prediction.dtype)
            return DRMOutput(
                coarse_count=prediction,
                candidate_predictions=prediction.unsqueeze(-1),
                selector_weights=None,
                regularization=prediction.sum() * 0.0,
            )

        experts = [cast(_Expert, expert) for expert in self.experts.values()]
        candidates = torch.cat(
            [smooth_hinge(expert(pooled_last)) for expert in experts],
            dim=-1,
        )
        candidates = candidates * coarse_active.unsqueeze(-1).to(candidates.dtype)

        spatial_numerator = (z * mask.unsqueeze(-1)).sum(dim=(2, 3))
        spatial_denominator = mask.sum(dim=(2, 3)).unsqueeze(-1)
        global_features = spatial_numerator / spatial_denominator.clamp_min(
            torch.finfo(z.dtype).eps
        )
        assert self.selector is not None
        selector_weights = torch.softmax(self.selector(global_features), dim=-1)
        coarse_count = stack_candidate_predictions(candidates, selector_weights)
        regularization = torch.stack(
            [expert.regularization() for expert in experts]
        ).sum()

        return DRMOutput(
            coarse_count=coarse_count,
            candidate_predictions=candidates,
            selector_weights=selector_weights,
            regularization=regularization,
        )


# Concise compatibility aliases for callers that name the component rather
# than the model.
DynamicRegressionModule = DynamicRegressionModel
DRM = DynamicRegressionModel


__all__ = [
    "AdaBoostExpert",
    "DRM",
    "DRMOutput",
    "DecisionTreeExpert",
    "DynamicRegressionModel",
    "DynamicRegressionModule",
    "EXPERT_NAMES",
    "EXPERT_REGISTRY",
    "ElasticNetExpert",
    "GradientBoostingExpert",
    "KNNExpert",
    "LassoExpert",
    "LinearExpert",
    "RandomForestExpert",
    "RidgeExpert",
    "SVRExpert",
    "masked_mean_pool",
    "smooth_hinge",
    "stack_candidate_predictions",
]
