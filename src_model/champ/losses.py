"""Losses and scale-aware pooling utilities for CHAMP."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

Tensor = torch.Tensor


def _factor_pair(factor: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(factor, int):
        pair = (factor, factor)
    else:
        values = tuple(int(value) for value in factor)
        if len(values) != 2:
            raise ValueError("factor must be an int or a pair")
        pair = values
    if pair[0] < 1 or pair[1] < 1:
        raise ValueError("pooling factors must be positive")
    return pair


def _broadcast_mask(mask: Tensor | None, value: Tensor) -> Tensor:
    if mask is None:
        return torch.ones_like(value, dtype=torch.bool)
    mask = mask.to(device=value.device)
    if mask.shape == value.shape:
        return mask > 0
    if value.ndim < 2:
        raise ValueError("masked values need at least two dimensions")

    height, width = value.shape[-2:]
    if mask.ndim == 2:
        if tuple(mask.shape) != (height, width):
            raise ValueError("mask spatial shape does not match value")
        mask = mask.reshape((1,) * (value.ndim - 2) + (height, width))
    elif all(
        (
            mask.ndim == value.ndim - 1,
            value.ndim >= 3,
            tuple(mask.shape[-2:]) == (height, width),
            mask.shape[0] in (1, value.shape[0]),
        )
    ):
        mask = mask.unsqueeze(1)
    try:
        return torch.broadcast_to(mask > 0, value.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} cannot broadcast to {tuple(value.shape)}"
        ) from exc


def _masked_mean(value: Tensor, mask: Tensor | None) -> Tensor:
    valid = _broadcast_mask(mask, value)
    denominator = valid.sum()
    if int(denominator.detach().cpu()) == 0:
        raise ValueError("masked reduction has no valid elements")
    return torch.where(valid, value, torch.zeros_like(value)).sum() / denominator


def masked_mse(
    prediction: Tensor, target: Tensor, mask: Tensor | None = None
) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    return _masked_mean((prediction - target) ** 2, mask)


def masked_mae(
    prediction: Tensor, target: Tensor, mask: Tensor | None = None
) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    return _masked_mean((prediction - target).abs(), mask)


def weighted_event_bce(
    logits: Tensor,
    target_event: Tensor,
    mask: Tensor | None = None,
    *,
    pos_weight: float = 2.0,
    neg_weight: float = 1.0,
) -> Tensor:
    """Weighted BCE from equations 19-20, normalized by valid elements."""

    if logits.shape != target_event.shape:
        raise ValueError("logits and target_event must have the same shape")
    if pos_weight <= 0.0 or neg_weight <= 0.0:
        raise ValueError("event class weights must be positive")
    target = target_event.to(dtype=logits.dtype, device=logits.device)
    if torch.any((target < 0) | (target > 1)):
        raise ValueError("target_event values must be in [0, 1]")
    element_loss = float(pos_weight) * target * F.softplus(-logits)
    element_loss += float(neg_weight) * (1.0 - target) * F.softplus(logits)
    return _masked_mean(element_loss, mask)


def sum_pool2d(
    fine_value: Tensor,
    factor: int | Sequence[int],
    active_mask: Tensor | None = None,
) -> Tensor:
    """Aggregate counts, padding only the right/bottom edges to a ceil grid."""

    if fine_value.ndim < 2:
        raise ValueError("fine_value must have spatial dimensions")
    factor_h, factor_w = _factor_pair(factor)
    height, width = fine_value.shape[-2:]
    pad_h = (-height) % factor_h
    pad_w = (-width) % factor_w
    valid = _broadcast_mask(active_mask, fine_value)
    masked = torch.where(valid, fine_value, torch.zeros_like(fine_value))
    leading = fine_value.shape[:-2]
    flat = masked.reshape(-1, 1, height, width)
    if pad_h or pad_w:
        flat = F.pad(flat, (0, pad_w, 0, pad_h))
    pooled = F.avg_pool2d(
        flat,
        kernel_size=(factor_h, factor_w),
        stride=(factor_h, factor_w),
    )
    pooled = pooled * (factor_h * factor_w)
    return pooled.reshape(
        *leading,
        (height + pad_h) // factor_h,
        (width + pad_w) // factor_w,
    )


def active_mean_pool2d(
    features: Tensor,
    active_mask: Tensor,
    factor: int | Sequence[int],
) -> Tensor:
    """Pool active features, excluding right/bottom padding from the mean."""

    if features.ndim != 5:
        raise ValueError("features must have shape [B,T,H,W,C]")
    batch, steps, height, width, channels = features.shape
    factor_h, factor_w = _factor_pair(factor)
    pad_h = (-height) % factor_h
    pad_w = (-width) % factor_w

    mask = active_mask.to(device=features.device)
    if mask.ndim == 2:
        mask = mask.view(1, 1, height, width, 1)
    elif mask.ndim == 3:
        if mask.shape[0] not in (1, batch):
            raise ValueError("active_mask batch dimension does not match features")
        mask = mask.view(mask.shape[0], 1, height, width, 1)
    elif mask.ndim == 4:
        mask = mask.unsqueeze(-1)
    elif mask.ndim != 5:
        raise ValueError("active_mask must have 2, 3, 4, or 5 dimensions")
    try:
        mask = torch.broadcast_to(mask > 0, (batch, steps, height, width, 1)).to(
            dtype=features.dtype
        )
    except RuntimeError as exc:
        raise ValueError("active_mask cannot broadcast to features") from exc

    feature_maps = (
        (features * mask)
        .reshape(batch * steps, height, width, channels)
        .permute(0, 3, 1, 2)
    )
    mask_maps = mask.reshape(batch * steps, height, width, 1).permute(0, 3, 1, 2)
    if pad_h or pad_w:
        padding = (0, pad_w, 0, pad_h)
        feature_maps = F.pad(feature_maps, padding)
        mask_maps = F.pad(mask_maps, padding)
    area = factor_h * factor_w
    numerator = (
        F.avg_pool2d(
            feature_maps,
            kernel_size=(factor_h, factor_w),
            stride=(factor_h, factor_w),
        )
        * area
    )
    denominator = (
        F.avg_pool2d(
            mask_maps,
            kernel_size=(factor_h, factor_w),
            stride=(factor_h, factor_w),
        )
        * area
    )
    coarse_h = (height + pad_h) // factor_h
    coarse_w = (width + pad_w) // factor_w
    numerator = numerator.permute(0, 2, 3, 1).reshape(
        batch, steps, coarse_h, coarse_w, channels
    )
    denominator = denominator.permute(0, 2, 3, 1).reshape(
        batch, steps, coarse_h, coarse_w, 1
    )
    return torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(1.0),
        torch.zeros_like(numerator),
    )


active_pool2d = active_mean_pool2d


def hierarchical_consistency_loss(
    coarse_prediction: Tensor,
    fine_prediction: Tensor,
    factor: int | Sequence[int],
    *,
    fine_active_mask: Tensor | None = None,
    coarse_active_mask: Tensor | None = None,
) -> Tensor:
    aggregated_fine = sum_pool2d(fine_prediction, factor, active_mask=fine_active_mask)
    if coarse_prediction.shape != aggregated_fine.shape:
        raise ValueError(
            "coarse_prediction shape must match the pooled fine prediction"
        )

    valid: Tensor | None = coarse_active_mask
    if fine_active_mask is not None:
        fine_valid = _broadcast_mask(fine_active_mask, fine_prediction)
        covered = (
            sum_pool2d(
                torch.ones_like(fine_prediction),
                factor,
                active_mask=fine_valid,
            )
            > 0
        )
        valid = (
            covered
            if valid is None
            else covered & _broadcast_mask(valid, coarse_prediction)
        )
    return masked_mse(coarse_prediction, aggregated_fine, valid)


consistency_loss = hierarchical_consistency_loss


def selector_smoothness_loss(weights: Tensor, delta_weight: float = 0.001) -> Tensor:
    """Equation 10: time-summed hinge penalty, averaged over trajectories."""

    if weights.ndim < 2:
        raise ValueError("weights must end with [T,K]")
    if weights.shape[-1] < 1:
        raise ValueError("weights need at least one candidate")
    if delta_weight < 0.0:
        raise ValueError("delta_weight must be non-negative")
    if weights.shape[-2] < 2:
        return weights.sum() * 0.0

    movement = torch.linalg.vector_norm(
        weights[..., 1:, :] - weights[..., :-1, :], dim=-1
    )
    per_step = torch.relu(movement - float(delta_weight)).square()
    return per_step.sum(dim=-1).mean()


temporal_smoothness_loss = selector_smoothness_loss


def joint_loss(
    coarse_loss: Tensor,
    fine_loss: Tensor,
    event_loss: Tensor | None = None,
    consistency_loss_value: Tensor | None = None,
    smoothness_loss: Tensor | None = None,
    *,
    lambda_event: float = 0.2,
    lambda_cons: float = 0.01,
    lambda_smooth: float = 0.001,
) -> Tensor:
    """Compose equation 22 from already reduced scalar components."""

    if coarse_loss.ndim or fine_loss.ndim:
        raise ValueError("coarse_loss and fine_loss must be scalar tensors")
    for name, coefficient in (
        ("lambda_event", lambda_event),
        ("lambda_cons", lambda_cons),
        ("lambda_smooth", lambda_smooth),
    ):
        if coefficient < 0.0:
            raise ValueError(f"{name} must be non-negative")

    total = coarse_loss + fine_loss
    optional = (
        ("event_loss", event_loss, lambda_event),
        ("consistency_loss", consistency_loss_value, lambda_cons),
        ("smoothness_loss", smoothness_loss, lambda_smooth),
    )
    for name, component, coefficient in optional:
        if component is None:
            continue
        if component.ndim:
            raise ValueError(f"{name} must be a scalar tensor")
        if component.device != total.device:
            raise ValueError("all loss components must use the same device")
        total = total + float(coefficient) * component
    return total


__all__ = [
    "active_mean_pool2d",
    "active_pool2d",
    "consistency_loss",
    "hierarchical_consistency_loss",
    "joint_loss",
    "masked_mae",
    "masked_mse",
    "selector_smoothness_loss",
    "sum_pool2d",
    "temporal_smoothness_loss",
    "weighted_event_bce",
]
