import torch

from hvtorch import utils

def mc(points:torch.Tensor, ref_point:torch.Tensor, num_samples:int)->torch.float:
    """Monte Carloによるhyper volumeの計算

    Args:
        points (torch.Tensor): パレート解の点群。shapeは(N, M)で、Nは点の数、Mは目的関数の数。
        ref_point (torch.Tensor): 参照点。shapeは(M,)で、Mは目的関数の数。
        num_samples (int): サンプリング数。
    Returns:
        torch.float: hyper volumeの値。
    Note:
        * 目的関数がすべて最小化であることを前提としている。
        * pointsはnon-dominatedであることを前提としている。
    """
    if points.shape[0] == 0:
        return torch.zeros((), dtype=ref_point.dtype, device=ref_point.device)

    # 参照点とパレート解の範囲を決定
    lower_bounds = torch.min(points, dim=0).values
    upper_bounds = ref_point

    # ランダムサンプリング
    samples = torch.rand((num_samples, points.shape[1]), dtype=points.dtype, device=points.device)
    samples = samples * (upper_bounds - lower_bounds) + lower_bounds

    dominated = utils.is_dominated(samples, points)

    hv_estimate = torch.sum(dominated) / num_samples
    volume = torch.prod(upper_bounds - lower_bounds)

    return hv_estimate * volume