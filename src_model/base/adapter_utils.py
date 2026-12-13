from __future__ import annotations

import numpy as np
import torch


def active_node_indices(active_mask: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    mask = active_mask.detach().cpu().numpy() if isinstance(active_mask, torch.Tensor) else np.asarray(active_mask)
    mask = mask > 0
    flat_active = np.flatnonzero(mask.reshape(-1))
    if flat_active.size == 0:
        flat_active = np.arange(mask.size, dtype=np.int64)
    coords = np.column_stack(np.unravel_index(flat_active, mask.shape)).astype(np.int64)
    return flat_active.astype(np.int64), coords


def grid_to_active_nodes(grid: torch.Tensor, active_indices: torch.Tensor) -> torch.Tensor:
    if grid.dim() == 3:
        batch, height, width = grid.shape
        flat = grid.reshape(batch, height * width)
        return flat.index_select(dim=1, index=active_indices)
    if grid.dim() == 4:
        batch, steps, height, width = grid.shape
        flat = grid.reshape(batch, steps, height * width)
        return flat.index_select(dim=2, index=active_indices)
    raise ValueError(f"Unsupported grid shape: {tuple(grid.shape)}")


def active_nodes_to_grid(
    nodes: torch.Tensor,
    active_indices: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    if nodes.dim() == 2:
        batch, node_count = nodes.shape
        grid = nodes.new_zeros((batch, height * width))
        grid[:, active_indices] = nodes
        return grid.view(batch, height, width)
    if nodes.dim() == 3:
        batch, steps, node_count = nodes.shape
        grid = nodes.new_zeros((batch, steps, height * width))
        grid[:, :, active_indices] = nodes
        return grid.view(batch, steps, height, width)
    raise ValueError(f"Unsupported node tensor shape: {tuple(nodes.shape)}")


def marks_to_calendar(marks: torch.Tensor, start_offset: int = 0) -> torch.Tensor:
    if marks.dim() != 3 or marks.shape[-1] < 2:
        raise ValueError(f"Expected marks [B, T, 2+], got {tuple(marks.shape)}")
    batch, steps, _ = marks.shape
    device = marks.device
    offsets = torch.arange(start_offset, start_offset + steps, device=device, dtype=torch.long)
    month = ((offsets // 30) % 12 + 1).view(1, steps, 1).expand(batch, -1, -1)
    day = ((offsets % 30) + 1).view(1, steps, 1).expand(batch, -1, -1)
    weekday = marks[..., :1].long() % 7
    hour = marks[..., 1:2].long() % 24
    minute = torch.zeros((batch, steps, 1), device=device, dtype=torch.long)
    return torch.cat([month, day, weekday, hour, minute], dim=-1)


def shifted_grid_target(seq: torch.Tensor, hist_len: int) -> torch.Tensor:
    if seq.dim() == 5:
        seq = seq[:, 0]
    if seq.dim() != 4:
        raise ValueError(f"Expected seq [B, 1, T, H, W] or [B, T, H, W], got {tuple(seq.shape)}")
    if seq.shape[1] < hist_len + 1:
        raise ValueError(
            f"Need seq length >= hist_len + 1 to build shifted target, got {seq.shape[1]} vs {hist_len + 1}"
        )
    return seq[:, 1 : hist_len + 1]
