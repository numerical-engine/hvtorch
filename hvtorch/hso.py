import torch

from hvtorch.utils import choose_pareto_front

def hso(points:torch.Tensor, ref_point:torch.Tensor)->torch.float:
    """Hypervolume by Slicing Objevticvesによるhyper volumeの計算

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

        # Slice by the first objective and recurse on remaining objectives.
        order = torch.argsort(pts[:, 0])
        sorted_pts = pts[order]

        hv_value = torch.zeros((), dtype=pts.dtype, device=pts.device)
        upper = ref[0]

        for i in range(sorted_pts.shape[0] - 1, -1, -1):
            x0 = sorted_pts[i, 0]
            if x0 >= upper:
                continue

            width = upper - x0
            slice_points = sorted_pts[: i + 1, 1:]
            slice_points = choose_pareto_front(slice_points)

            hv_value = hv_value + _hv(slice_points, ref[1:]) * width
            upper = x0

        return hv_value

    return _hv(points, ref_point)