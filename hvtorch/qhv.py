import torch

from hvtorch.utils import choose_pareto_front

def qhv(points:torch.Tensor, ref_point:torch.Tensor)->torch.float:
    """Quick Hypervolumeによるhyper volumeの計算

    Args:
        points (torch.Tensor): パレート解の点群。shapeは(N, M)で、Nは点の数、Mは目的関数の数。
        ref_point (torch.Tensor): 参照点。shapeは(M,)で、Mは目的関数の数。
    Returns:
        torch.float: hyper volumeの値。
    Note:
        * 目的関数がすべて最小化であることを前提としている。
        * pointsはnon-dominatedであることを前提としている。
    """
    if points.shape[0] == 0:
        return torch.zeros((), dtype=ref_point.dtype, device=ref_point.device)

    def _hv(pts: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if pts.shape[0] == 0:
            return torch.zeros((), dtype=pts.dtype, device=pts.device)

        dim = pts.shape[1]
        if dim == 1:
            best = torch.min(pts[:, 0])
            return torch.clamp(ref[0] - best, min=0)

        # Slice on the last objective and recurse on remaining objectives.
        coords = torch.unique(pts[:, -1])
        coords, _ = torch.sort(coords)

        hv_value = torch.zeros((), dtype=pts.dtype, device=pts.device)
        upper = ref[-1]

        for z in reversed(coords):
            if z >= upper:
                continue

            width = upper - z
            slice_points = pts[pts[:, -1] <= z][:, :-1]
            slice_points = choose_pareto_front(slice_points)

            hv_value = hv_value + _hv(slice_points, ref[:-1]) * width
            upper = z

        return hv_value

    return _hv(points, ref_point)