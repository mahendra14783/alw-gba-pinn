"""
Collocation point samplers for all benchmark problems.

Provides Latin Hypercube Sampling (LHS) for interior points,
and uniform sampling on boundaries.
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional


def _lhs(n: int, d: int, seed: int = 0) -> np.ndarray:
    """
    Latin Hypercube Sampling: returns (n, d) array in [0, 1]^d.
    Each dimension is divided into n equal intervals, one sample per interval.
    """
    rng = np.random.default_rng(seed)
    result = np.zeros((n, d))
    for j in range(d):
        intervals = np.arange(n) / n
        offsets   = rng.uniform(0, 1/n, n)
        result[:, j] = rng.permutation(intervals + offsets)
    return result


def _to_tensor(arr: np.ndarray, device, requires_grad: bool = False) -> torch.Tensor:
    t = torch.tensor(arr, dtype=torch.float32, device=device)
    return t.requires_grad_(requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# 1. Cylinder Flow Sampler
# ══════════════════════════════════════════════════════════════════════════════

class CylinderFlowSampler:
    """
    Sample collocation, boundary, and initial condition points
    for flow past a circular cylinder.

    Domain: x ∈ [-2, 10], y ∈ [-2, 2], t ∈ [0, 200]
    Cylinder: x² + y² = R² = 0.25 (R=0.5, D=1)
    """

    def __init__(
        self,
        n_pde:   int = 10000,
        n_bc:    int = 1000,
        n_ic:    int = 1000,
        x_range: Tuple[float, float] = (-2.0, 10.0),
        y_range: Tuple[float, float] = (-2.0,  2.0),
        t_range: Tuple[float, float] = (0.0, 200.0),
        R:       float = 0.5,
        tol:     float = 1e-3,
        seed:    int   = 42,
    ):
        self.n_pde   = n_pde
        self.n_bc    = n_bc
        self.n_ic    = n_ic
        self.x_range = x_range
        self.y_range = y_range
        self.t_range = t_range
        self.R       = R
        self.tol     = tol
        self.seed    = seed

    def sample_pde(self, device) -> Tuple[torch.Tensor, ...]:
        """Interior collocation points (excluding cylinder interior)."""
        pts = []
        rng = np.random.default_rng(self.seed)
        while len(pts) < self.n_pde:
            batch = _lhs(self.n_pde * 2, 3, seed=rng.integers(1e6))
            x = batch[:, 0] * (self.x_range[1] - self.x_range[0]) + self.x_range[0]
            y = batch[:, 1] * (self.y_range[1] - self.y_range[0]) + self.y_range[0]
            t = batch[:, 2] * (self.t_range[1] - self.t_range[0]) + self.t_range[0]
            mask = (x**2 + y**2) >= (self.R**2 + self.tol)
            pts.extend(np.stack([x[mask], y[mask], t[mask]], axis=1).tolist())
            if len(pts) >= self.n_pde:
                break
        pts = np.array(pts[:self.n_pde])
        x = _to_tensor(pts[:, 0:1], device, requires_grad=True)
        y = _to_tensor(pts[:, 1:2], device, requires_grad=True)
        t = _to_tensor(pts[:, 2:3], device, requires_grad=True)
        return x, y, t

    def sample_bc_cylinder(self, device) -> Tuple[torch.Tensor, ...]:
        """Points on cylinder surface (uniform angle × uniform time)."""
        n = self.n_bc // 3
        rng = np.random.default_rng(self.seed + 1)
        theta = rng.uniform(0, 2 * np.pi, n)
        t     = rng.uniform(*self.t_range, n)
        x = self.R * np.cos(theta)
        y = self.R * np.sin(theta)
        return (
            _to_tensor(x[:, None], device),
            _to_tensor(y[:, None], device),
            _to_tensor(t[:, None], device),
        )

    def sample_bc_inlet(self, device) -> Tuple[torch.Tensor, ...]:
        """Inlet boundary x = x_min."""
        n = self.n_bc // 3
        rng = np.random.default_rng(self.seed + 2)
        y = rng.uniform(*self.y_range, n)
        t = rng.uniform(*self.t_range, n)
        x = np.full(n, self.x_range[0])
        return (
            _to_tensor(x[:, None], device),
            _to_tensor(y[:, None], device),
            _to_tensor(t[:, None], device),
        )

    def sample_bc_walls(self, device) -> Tuple[torch.Tensor, ...]:
        """Top and bottom walls y = ±y_max."""
        n = self.n_bc // 3
        rng = np.random.default_rng(self.seed + 3)
        x = rng.uniform(*self.x_range, n)
        t = rng.uniform(*self.t_range, n)
        y_top = np.full(n // 2, self.y_range[1])
        y_bot = np.full(n - n // 2, self.y_range[0])
        y = np.concatenate([y_top, y_bot])
        x_all = np.concatenate([x[:n//2], x[n//2:]])
        t_all = np.concatenate([t[:n//2], t[n//2:]])
        return (
            _to_tensor(x_all[:, None], device),
            _to_tensor(y_all[:, None] if False else y[:, None], device),
            _to_tensor(t_all[:, None], device),
        )

    def sample_ic(self, device) -> Tuple[torch.Tensor, ...]:
        """Initial condition points at t=0."""
        pts = _lhs(self.n_ic * 3, 2, seed=self.seed + 4)
        x = pts[:, 0] * (self.x_range[1] - self.x_range[0]) + self.x_range[0]
        y = pts[:, 1] * (self.y_range[1] - self.y_range[0]) + self.y_range[0]
        mask = (x**2 + y**2) >= (self.R**2 + self.tol)
        x = x[mask][:self.n_ic]
        y = y[mask][:self.n_ic]
        t = np.zeros(len(x))
        return (
            _to_tensor(x[:, None], device),
            _to_tensor(y[:, None], device),
            _to_tensor(t[:, None], device),
        )

    def sample_all(self, device) -> Dict[str, Tuple[torch.Tensor, ...]]:
        """Sample all point sets. Returns dict for trainer."""
        return {
            "pde":    self.sample_pde(device),
            "cyl":    self.sample_bc_cylinder(device),
            "inlet":  self.sample_bc_inlet(device),
            "walls":  self.sample_bc_walls(device),
            "ic":     self.sample_ic(device),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 2. Burgers Equation Sampler
# ══════════════════════════════════════════════════════════════════════════════

class BurgersSampler:
    """
    Collocation points for 2D steady Burgers on [0,1]×[0,1].
    """

    def __init__(self, n_pde: int = 10000, n_bc: int = 1000, seed: int = 42):
        self.n_pde = n_pde
        self.n_bc  = n_bc
        self.seed  = seed

    def sample_pde(self, device) -> Tuple[torch.Tensor, torch.Tensor]:
        pts = _lhs(self.n_pde, 2, seed=self.seed)
        x = _to_tensor(pts[:, 0:1], device, requires_grad=True)
        y = _to_tensor(pts[:, 1:2], device, requires_grad=True)
        return x, y

    def sample_bc(self, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Points on all four edges of [0,1]×[0,1]."""
        rng = np.random.default_rng(self.seed + 10)
        n4  = self.n_bc // 4
        # bottom, top, left, right
        pts = []
        for xi, yi in [
            (rng.uniform(0, 1, n4), np.zeros(n4)),
            (rng.uniform(0, 1, n4), np.ones(n4)),
            (np.zeros(n4),          rng.uniform(0, 1, n4)),
            (np.ones(n4),           rng.uniform(0, 1, n4)),
        ]:
            pts.append(np.stack([xi, yi], axis=1))
        pts = np.vstack(pts)
        x = _to_tensor(pts[:, 0:1], device)
        y = _to_tensor(pts[:, 1:2], device)
        return x, y


# ══════════════════════════════════════════════════════════════════════════════
# 3. Lid-Driven Cavity Sampler
# ══════════════════════════════════════════════════════════════════════════════

class LidCavitySampler:
    """
    Collocation points for 2D steady lid-driven cavity on [0,1]×[0,1].
    """

    def __init__(self, n_pde: int = 8000, n_bc: int = 800, seed: int = 42):
        self.n_pde = n_pde
        self.n_bc  = n_bc
        self.seed  = seed

    def sample_pde(self, device) -> Tuple[torch.Tensor, torch.Tensor]:
        pts = _lhs(self.n_pde, 2, seed=self.seed)
        x = _to_tensor(pts[:, 0:1], device, requires_grad=True)
        y = _to_tensor(pts[:, 1:2], device, requires_grad=True)
        return x, y

    def sample_bc_lid(self, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Top lid: y=1, uniform x."""
        rng = np.random.default_rng(self.seed + 20)
        x   = rng.uniform(0, 1, self.n_bc // 4)
        y   = np.ones_like(x)
        return _to_tensor(x[:, None], device), _to_tensor(y[:, None], device)

    def sample_bc_walls(self, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Bottom, left, right walls (no-slip u=v=0)."""
        rng = np.random.default_rng(self.seed + 21)
        n3  = self.n_bc - self.n_bc // 4
        pts = []
        for xi, yi in [
            (rng.uniform(0, 1, n3 // 3),  np.zeros(n3 // 3)),
            (np.zeros(n3 // 3),            rng.uniform(0, 1, n3 // 3)),
            (np.ones(n3 - 2*(n3//3)),      rng.uniform(0, 1, n3 - 2*(n3//3))),
        ]:
            pts.append(np.stack([xi, yi], axis=1))
        pts = np.vstack(pts)
        return _to_tensor(pts[:, 0:1], device), _to_tensor(pts[:, 1:2], device)
