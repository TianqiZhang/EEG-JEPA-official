"""Paired visible-token constraints. Run outside autocast."""
import math
import torch
from models.eeg_jepa import compute_vcreg

EPS = 1e-6
GAMMA = 9.
RIDGE = 1e-3


def paired(h, z, valid, seed, cap=8192):
    # Rank valid tokens randomly within windows, then interleave windows.
    g = torch.Generator(device=h.device).manual_seed(seed)
    scores = torch.rand(valid.shape, generator=g, device=h.device)
    rank = scores.masked_fill(~valid, 2).argsort(1).argsort(1)
    order = (rank + scores).masked_fill(~valid, torch.inf).flatten().argsort()
    ix = order[valid.flatten()[order]][:cap]
    return h.flatten(0, 1)[ix], z.detach().flatten(0, 1)[ix]


def vc(x):
    valid = torch.ones(len(x), device=x.device, dtype=torch.bool)
    v, c, _ = compute_vcreg([x], [x], valid, valid, use_target=False,
                            max_samples=len(x))
    return v + .1*c


def chol_log(a):
    return 2 * torch.linalg.cholesky(a).diagonal().log().sum()


def moments(x):
    n, d = x.shape
    m = min(d, n-1)
    y = x - x.mean(0)
    cov = y.T @ y / n
    eye = torch.eye(d, device=x.device, dtype=x.dtype)
    e = x.square().mean().clamp_min(EPS)
    exc = chol_log(eye + GAMMA*cov/e) / (m*math.log1p(GAMMA*d/m))
    factor = torch.linalg.cholesky(cov + RIDGE*cov.diagonal().mean().clamp_min(EPS)*eye)
    return y, factor, exc


def supply(h, z):
    z = z.detach()
    x, a, eh = moments(h)
    y, b, ez = moments(z)
    left = torch.linalg.solve_triangular(a, x.T @ y / len(h), upper=False)
    kt = torch.linalg.solve_triangular(b, left.T, upper=False)
    eye = torch.eye(h.size(1), device=h.device, dtype=h.dtype)
    m = min(len(h)-1, h.size(1), z.size(1))
    tr = chol_log(eye + GAMMA*(kt.T @ kt)) / (m*math.log1p(GAMMA))
    ref = vc(torch.zeros_like(z))
    if not ref > 0:
        raise ArithmeticError("invalid collapse reference")
    raw = 1 - vc(z)/ref
    qreg = raw.clamp(0, 1)
    q = (qreg * ez.clamp_min(0)).sqrt()
    k = torch.minimum(eh, tr)
    loss = ((q+EPS).log() - (k+EPS).log()).relu().square()
    metrics = dict(q=q, k=k, qreg=qreg, clipped=raw != qreg, exc_h=eh, exc_z=ez,
                   transfer=tr, active=q > k, h_limits=eh <= tr)
    return loss, {key: float(v.detach()) for key, v in metrics.items()}


def extra(arm, h, z, valid, seed, cap=8192):
    h, z = paired(h, z, valid, seed, cap)
    if len(h) < 2:
        return h.sum()*0, {"skipped": 1}
    if arm == "C":
        return vc(h), {}
    if arm == "D":
        return supply(h, z)
    raise ValueError(arm)
