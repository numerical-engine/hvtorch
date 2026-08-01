import torch

def choose_pareto_front(points:torch.Tensor)->torch.Tensor:
    """点群から支配されていない解のみ抽出

    Args:
        points (torch.Tensor): 点群。shapeは(N, M)で、Nは点の数、Mは目的関数の数。
    Returns:
        torch.Tensor: パレート解。shapeは(P, M)で、Pはパレート解の数。
    Note:
        * 目的関数がすべて最小化であることを前提としている。
    """
    # points[i] が points[j] を支配する条件:
    #   全目的で points[i] <= points[j] かつ いずれかで points[i] < points[j]
    less_equal = points[:, None, :] <= points[None, :, :]
    strictly_less = points[:, None, :] < points[None, :, :]

    dominates = less_equal.all(dim=2) & strictly_less.any(dim=2)
    dominated = dominates.any(dim=0)

    return points[~dominated]

def is_dominated(point:torch.Tensor, points:torch.Tensor):
    """点または点群が点群に支配されているか判定

    Args:
        point (torch.Tensor): 判定する点または点群。shapeは(M,)または(K, M)。
        points (torch.Tensor): 点群。shapeは(N, M)で、Nは点の数、Mは目的関数の数。
    Returns:
        bool | torch.Tensor:
            pointが(M,)のとき bool。
            pointが(K, M)のとき shape (K,) のBoolTensor。
    Note:
        * 目的関数がすべて最小化であることを前提としている。
    """
    if point.ndim == 1:
        less_equal = points <= point
        strictly_less = points < point
        dominates = less_equal.all(dim=1) & strictly_less.any(dim=1)
        return dominates.any().item()
    
    less_equal = points[:, None, :] <= point[None, :, :]
    strictly_less = points[:, None, :] < point[None, :, :]

    dominates = less_equal.all(dim=2) & strictly_less.any(dim=2)
    return dominates.any(dim=0)

