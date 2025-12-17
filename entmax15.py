import torch
from torch.autograd import Function

import torch.nn as nn

def _make_ix_like(X, dim):
    d = X.size(dim)
    rho = torch.arange(1, d + 1, device=X.device, dtype=X.dtype)
    view = [1] * X.dim()
    view[0] = -1
    return rho.view(view).transpose(0, dim)

def _entmax_threshold_and_support(X, dim=-1, k=None):
    if k is None or k >= X.shape[dim]:
        Xsrt, _ = torch.sort(X, dim=dim, descending=True)
    else:
        Xsrt, _ = torch.topk(X, k=k, dim=dim)

    rho = _make_ix_like(Xsrt, dim)
    mean = Xsrt.cumsum(dim) / rho
    mean_sq = (Xsrt ** 2).cumsum(dim) / rho
    ss = rho * (mean_sq - mean ** 2)
    delta = (1 - ss) / rho
    delta_nz = torch.clamp(delta, 0)

    tau = mean - torch.sqrt(delta_nz)

    support_size = (tau <= Xsrt).sum(dim).unsqueeze(dim)
    tau_star = tau.gather(dim, support_size - 1)

    if k is not None and k < X.shape[dim]:
        unsolved = (support_size == k).squeeze(dim)
        if torch.any(unsolved):
            X_ = X[unsolved]
            tau_, ss_ = _entmax_threshold_and_support(X_, dim=-1, k=2 * k)
            tau_star[unsolved] = tau_
            support_size[unsolved] = ss_

    return tau_star, support_size

class Entmax15Function(Function):
    @classmethod
    def forward(cls, ctx, X, dim=-1, T=1.0, g=1.0, k=None):
        ctx.dim = dim
        ctx.T = T
        ctx.g = g

        max_val, _ = X.max(dim=dim, keepdim=True)
        X = (X - max_val) / T
        X = X / 2

        tau_star, _ = _entmax_threshold_and_support(X, dim=dim, k=k)
        Y = torch.clamp(X - tau_star, min=0) ** 2
        Y = g * Y  # 加上常数 g

        ctx.save_for_backward(Y)

        return Y

    @classmethod
    def backward(cls, ctx, dY):
        Y, = ctx.saved_tensors
        T = ctx.T
        g = ctx.g
        dim = ctx.dim

        gppr = (Y / g).sqrt()  # 注意是除以g
        dX = dY * gppr

        q = dX.sum(dim) / gppr.sum(dim)
        q = q.unsqueeze(dim)
        dX -= q * gppr

        dX = dX / T  # 反向时除以温度

        return dX, None, None, None, None

def entmax15(X, dim=-1, T=1.0, g=1.0, k=None):
    """
    1.5-entmax with fixed temperature T and scaling factor g.

    Parameters:
    - X (torch.Tensor): Input tensor.
    - dim (int): Dimension to apply entmax.
    - T (float): Temperature (>0).
    - g (float): Scaling constant (>0).
    - k (int or None): Optional top-k optimization.

    Returns:
    - torch.Tensor: Sparse probability output.
    """
    return Entmax15Function.apply(X, dim, T, g, k)

class Entmax15(nn.Module):
    def __init__(self, dim=-1, T=1.0, g=4.0, k=None):
        super().__init__()
        self.dim = dim
        self.T = T
        self.g = g
        self.k = k

    def forward(self, X):
        return entmax15(X, dim=self.dim, T=self.T, g=self.g, k=self.k)