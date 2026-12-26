"""按等角度分桶的雷达最小池化，不依赖 Isaac Lab。"""

from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def _bin_indices(input_len: int, target_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # 首次调用可能处于 inference_mode，缓存的索引还要能用于有梯度的调用。
    with torch.inference_mode(False):
        edges = torch.round(torch.linspace(0, input_len, target_dim + 1, device=device, dtype=dtype)).long()
        start = edges[:-1].clamp_max(input_len - 1)
        last = torch.maximum(start, edges[1:] - 1)
        # 补齐窄桶时只重复本桶末元素，保留最小值相同情况下的首次命中位置。
        width = (input_len + target_dim - 1) // target_dim + 1
        offsets = torch.arange(width, device=device)
        return torch.minimum(start[:, None] + offsets, last[:, None])


def min_pool_resample_torch(scan: torch.Tensor, target_dim: int) -> torch.Tensor:
    """保持 round(linspace) 的分桶和空桶回退规则，避免按扇区同步读取设备标量。"""
    batch_size, input_len = scan.shape
    if input_len <= 0 or target_dim <= 0:
        raise ValueError("雷达输入长度和目标扇区数必须为正数")
    if input_len % target_dim == 0:
        return scan.reshape(batch_size, target_dim, input_len // target_dim).min(dim=-1).values

    indices = _bin_indices(input_len, target_dim, scan.device, torch.get_default_dtype())
    bins = scan.index_select(1, indices.flatten()).reshape(batch_size, target_dim, indices.shape[1])
    return bins.min(dim=-1).values
