"""Networks, training objectives, checkpoint selection, and learned-field wrappers.

Four models share one MLP architecture (3 hidden layers of width 64, SiLU, scalar
output) and the conditioning features (x_in, c, sin 2 pi c, cos 2 pi c, sin 4 pi c,
cos 4 pi c).  Training uses only the fixed sample dataset and fresh Gaussian
perturbations; no analytic score, label, or exact velocity enters any loss.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from torch import nn
from scipy.special import ndtri

from .data import P_DATA
from .fields import BETA_MAX, BETA_MIN, DELTA, K_TRAIN, SIGMA_1, SIGMA_L, SIGMAS, b_vp

KINDS = ("ddpm", "ncsn", "vp", "fm")
WIDTH, DEPTH = 64, 3
LR, BATCH, STEPS, VAL_EVERY = 1e-3, 256, 5000, 250
TRAIN_SEEDS = (0, 1, 2)
VAL_SEED, VAL_REPEATS = 2027, 4
LOG_SIGMA_RATIO = math.log(SIGMA_1 / SIGMA_L)


class MLP(nn.Module):
    def __init__(self, width: int = WIDTH, depth: int = DEPTH):
        super().__init__()
        layers, d = [], 6
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_in, c):
        tc = 2.0 * math.pi * c
        feats = torch.stack([x_in, c, torch.sin(tc), torch.cos(tc), torch.sin(2 * tc), torch.cos(2 * tc)], dim=-1)
        return self.net(feats).squeeze(-1)


def n_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def _B(t):
    return BETA_MIN * t + 0.5 * (BETA_MAX - BETA_MIN) * t * t


def ncsn_condition(sigma):
    return torch.log(sigma / SIGMA_L) / LOG_SIGMA_RATIO


def perturb(kind: str, d: torch.Tensor, gen: torch.Generator, coupling: str = "independent"):
    """Return (x_in, c, target, x, cond) in float64 for one minibatch of data d.

    ``coupling`` only affects 'fm': 'independent' (Part E), 'quantile' (oracle pairing
    Z = Phi^{-1}(F_data(D)), Part I) or 'sorted' (minibatch rank pairing, Part I).
    """
    n = d.shape[0]
    z = torch.randn(n, generator=gen, dtype=torch.float64)
    if kind == "ddpm":
        t = torch.randint(1, K_TRAIN + 1, (n,), generator=gen, dtype=torch.float64) / K_TRAIN
        abar = torch.exp(-_B(t))
        x = abar.sqrt() * d + (-torch.expm1(-_B(t))).sqrt() * z
        return x, t, z, x, t
    if kind == "ncsn":
        ell = torch.randint(0, len(SIGMAS), (n,), generator=gen)
        sigma = torch.as_tensor(SIGMAS, dtype=torch.float64)[ell]
        y = d + sigma * z
        return y / torch.sqrt(1.0 + sigma**2), ncsn_condition(sigma), z, y, sigma
    if kind == "vp":
        t = DELTA + (1.0 - DELTA) * torch.rand(n, generator=gen, dtype=torch.float64)
        x = torch.exp(-0.5 * _B(t)) * d + (-torch.expm1(-_B(t))).sqrt() * z
        return x, t, z, x, t
    if kind == "fm":
        r = torch.rand(n, generator=gen, dtype=torch.float64)
        if coupling == "quantile":
            u = torch.as_tensor(P_DATA.cdf(d.numpy()), dtype=torch.float64).clamp(1e-15, 1 - 1e-15)
            z = torch.as_tensor(ndtri(u.numpy()), dtype=torch.float64)
        elif coupling == "sorted":
            z_sorted = torch.sort(z).values
            z = torch.empty_like(z)
            z[torch.argsort(d)] = z_sorted
        elif coupling != "independent":
            raise ValueError(coupling)
        x = (1.0 - r) * z + r * d
        return x, r, d - z, x, r
    raise ValueError(kind)


def _validation_batch(kind, val, coupling):
    """Fixed held-out batch; the sorted coupling is formed within chunks of BATCH, as in training."""
    gen = torch.Generator().manual_seed(VAL_SEED)
    d = torch.as_tensor(np.tile(val, VAL_REPEATS), dtype=torch.float64)
    chunk = BATCH if coupling == "sorted" else d.shape[0]
    parts = [perturb(kind, d[i:i + chunk], gen, coupling)[:3] for i in range(0, d.shape[0], chunk)]
    x_in, c, target = (torch.cat(p) for p in zip(*parts))
    return x_in.float(), c.float(), target.float()


def train_model(kind: str, train: np.ndarray, val: np.ndarray, seed: int, steps: int = STEPS,
                coupling: str = "independent", threads: int = 4):
    """Adam, lr 1e-3, batch 256; select the checkpoint with the smallest held-out objective."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = MLP()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    train_t = torch.as_tensor(train, dtype=torch.float64)
    vx, vc, vt = _validation_batch(kind, val, coupling)
    best_val, best_state, best_step = math.inf, None, 0
    history, running = [], []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(0, train_t.shape[0], (BATCH,), generator=gen)
        x_in, c, target, _, _ = perturb(kind, train_t[idx], gen, coupling)
        loss = torch.mean((net(x_in.float(), c.float()) - target.float()) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running.append(loss.item())
        if step % VAL_EVERY == 0:
            with torch.no_grad():
                vloss = torch.mean((net(vx, vc) - vt) ** 2).item()
            history.append({"step": step, "train_loss": float(np.mean(running)), "val_loss": vloss})
            running = []
            if vloss < best_val:
                best_val, best_state, best_step = vloss, copy.deepcopy(net.state_dict()), step
    wall = time.perf_counter() - t0
    net.load_state_dict(best_state)
    net.eval()
    info = {"kind": kind, "seed": seed, "coupling": coupling, "best_step": best_step,
            "best_val": best_val, "train_wall_s": wall, "n_params": n_params(net), "history": history}
    return net, info


class LearnedField:
    """Wrap a trained net so that samplers see the same units as the oracle fields."""

    def __init__(self, net: MLP, kind: str):
        self.net, self.kind = net, kind

    @torch.no_grad()
    def raw(self, x, c):
        """Raw network output (noise or velocity prediction); c may be scalar or array."""
        x = np.asarray(x, dtype=float)
        c = np.asarray(c, dtype=float) * np.ones_like(x)
        if self.kind == "ncsn":
            x_in, cc = x / np.sqrt(1.0 + c**2), np.log(c / SIGMA_L) / LOG_SIGMA_RATIO
        else:
            x_in, cc = x, c
        out = self.net(torch.as_tensor(x_in, dtype=torch.float32), torch.as_tensor(cc, dtype=torch.float32))
        return out.double().numpy()

    def __call__(self, x, c):
        out = self.raw(x, c)
        if self.kind == "ncsn":       # eta = -sigma s  ->  s = -eta / sigma
            return -out / np.asarray(c, dtype=float)
        if self.kind == "vp":         # e = -b(t) s     ->  s = -e / b(t)
            return -out / b_vp(c)
        return out                    # DDPM: eps(x, t_j);  FM: velocity
