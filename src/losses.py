"""
Loss functions for all benchmark problems.

Each LossFunction class provides:
  - pde_loss(model, points)  : PDE residual MSE
  - bc_loss(model, points)   : boundary condition MSE (per-point and aggregate)
  - ic_loss(model, points)   : initial condition MSE (unsteady problems only)
  - total_loss(...)          : weighted sum

All derivatives are computed via PyTorch automatic differentiation.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

# ── Utility: autograd gradient helper ─────────────────────────────────────────

def grad(outputs: torch.Tensor, inputs: torch.Tensor, **kwargs) -> torch.Tensor:
    """Compute d(outputs) / d(inputs) via autograd."""
    return torch.autograd.grad(
        outputs, inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
        **kwargs
    )[0]


# ══════════════════════════════════════════════════════════════════════════════
# 1. Cylinder Flow (2D unsteady incompressible Navier-Stokes, Re=100)
# ══════════════════════════════════════════════════════════════════════════════

class CylinderFlowLoss:
    """
    Loss functions for 2D incompressible flow past a circular cylinder.

    Governing equations (non-dimensional):
        ∂u/∂x + ∂v/∂y = 0                                    (continuity)
        ρ(∂u/∂t + u∂u/∂x + v∂u/∂y) = -∂p/∂x + μ∇²u         (x-momentum)
        ρ(∂v/∂t + u∂v/∂x + v∂v/∂y) = -∂p/∂y + μ∇²v         (y-momentum)

    with ρ=1, μ=0.01, Re = U*D/ν = 100.
    """

    def __init__(self, rho: float = 1.0, mu: float = 0.01):
        self.rho = rho
        self.mu = mu

    def pde_loss(
        self,
        model: nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute PDE residuals at interior collocation points.

        Args:
            model: PINN network.
            x, y, t: Collocation coordinates, shape (N, 1), requires_grad=True.

        Returns:
            (loss, residuals_dict) where residuals_dict has keys
            'continuity', 'x_momentum', 'y_momentum'.
        """
        coords = torch.cat([x, y, t], dim=1)
        out = model(coords)
        u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]

        # First-order derivatives
        u_x = grad(u, x);  u_y = grad(u, y);  u_t = grad(u, t)
        v_x = grad(v, x);  v_y = grad(v, y);  v_t = grad(v, t)
        p_x = grad(p, x);  p_y = grad(p, y)

        # Second-order derivatives
        u_xx = grad(u_x, x);  u_yy = grad(u_y, y)
        v_xx = grad(v_x, x);  v_yy = grad(v_y, y)

        # Residuals
        r_cont  = u_x + v_y
        r_u_mom = self.rho * (u_t + u * u_x + v * u_y) + p_x - self.mu * (u_xx + u_yy)
        r_v_mom = self.rho * (v_t + u * v_x + v * v_y) + p_y - self.mu * (v_xx + v_yy)

        loss = torch.mean(r_cont**2 + r_u_mom**2 + r_v_mom**2)
        residuals = {
            "continuity": r_cont.detach(),
            "x_momentum": r_u_mom.detach(),
            "y_momentum": r_v_mom.detach(),
        }
        return loss, residuals

    def bc_loss(
        self,
        model: nn.Module,
        x_cyl: torch.Tensor, y_cyl: torch.Tensor, t_cyl: torch.Tensor,
        x_inlet: torch.Tensor, y_inlet: torch.Tensor, t_inlet: torch.Tensor,
        x_walls: torch.Tensor, y_walls: torch.Tensor, t_walls: torch.Tensor,
        U_inlet: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute boundary condition losses.

        Returns:
            (aggregate_bc_loss, per_point_losses) where per_point_losses has
            shape (N_total,) — used by GBA for per-point weighting.
        """
        all_losses = []

        # No-slip on cylinder: u=0, v=0
        coords_cyl = torch.cat([x_cyl, y_cyl, t_cyl], dim=1)
        out_cyl = model(coords_cyl)
        u_cyl, v_cyl = out_cyl[:, 0:1], out_cyl[:, 1:2]
        cyl_err = u_cyl**2 + v_cyl**2          # shape (N_cyl, 1)
        all_losses.append(cyl_err.squeeze(1))

        # Inlet: u=U_inlet, v=0
        coords_in = torch.cat([x_inlet, y_inlet, t_inlet], dim=1)
        out_in = model(coords_in)
        u_in, v_in = out_in[:, 0:1], out_in[:, 1:2]
        inlet_err = (u_in - U_inlet)**2 + v_in**2
        all_losses.append(inlet_err.squeeze(1))

        # Top/bottom walls: u=U_inlet, v=0
        coords_w = torch.cat([x_walls, y_walls, t_walls], dim=1)
        out_w = model(coords_w)
        u_w, v_w = out_w[:, 0:1], out_w[:, 1:2]
        wall_err = (u_w - U_inlet)**2 + v_w**2
        all_losses.append(wall_err.squeeze(1))

        per_point = torch.cat(all_losses, dim=0)   # (N_total,)
        aggregate = per_point.mean()
        return aggregate, per_point

    def ic_loss(
        self,
        model: nn.Module,
        x_ic: torch.Tensor, y_ic: torch.Tensor, t_ic: torch.Tensor,
        U0: float = 1.0,
    ) -> torch.Tensor:
        """
        Initial condition: u=U0, v=0, p=0 at t=0.
        """
        coords = torch.cat([x_ic, y_ic, t_ic], dim=1)
        out = model(coords)
        u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]
        loss = torch.mean((u - U0)**2 + v**2 + p**2)
        return loss


# ══════════════════════════════════════════════════════════════════════════════
# 2. 2D Steady Viscous Burgers Equation
# ══════════════════════════════════════════════════════════════════════════════

class BurgersLoss:
    """
    Loss functions for 2D steady viscous Burgers equation.

    Equations:
        u ∂u/∂x + v ∂u/∂y = ν ∇²u
        u ∂v/∂x + v ∂v/∂y = ν ∇²v

    Manufactured solution (used for validation):
        u(x,y) = -sin(πx)cos(πy)
        v(x,y) =  cos(πx)sin(πy)
    on domain [0,1]×[0,1].
    """

    def __init__(self, nu: float = 0.01):
        self.nu = nu

    def pde_loss(
        self,
        model: nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        coords = torch.cat([x, y], dim=1)
        out = model(coords)
        u, v = out[:, 0:1], out[:, 1:2]

        u_x = grad(u, x);  u_y = grad(u, y)
        v_x = grad(v, x);  v_y = grad(v, y)
        u_xx = grad(u_x, x);  u_yy = grad(u_y, y)
        v_xx = grad(v_x, x);  v_yy = grad(v_y, y)

        r_u = u * u_x + v * u_y - self.nu * (u_xx + u_yy)
        r_v = u * v_x + v * v_y - self.nu * (v_xx + v_yy)

        return torch.mean(r_u**2 + r_v**2)

    def bc_loss(
        self,
        model: nn.Module,
        x_bc: torch.Tensor,
        y_bc: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dirichlet BC from manufactured solution."""
        import math
        coords = torch.cat([x_bc, y_bc], dim=1)
        out = model(coords)
        u_pred, v_pred = out[:, 0:1], out[:, 1:2]

        u_exact = -torch.sin(math.pi * x_bc) * torch.cos(math.pi * y_bc)
        v_exact =  torch.cos(math.pi * x_bc) * torch.sin(math.pi * y_bc)

        per_point = (u_pred - u_exact)**2 + (v_pred - v_exact)**2
        per_point = per_point.squeeze(1)
        return per_point.mean(), per_point

    @staticmethod
    def exact_solution(x: torch.Tensor, y: torch.Tensor):
        """Manufactured analytical solution."""
        import math
        u = -torch.sin(math.pi * x) * torch.cos(math.pi * y)
        v =  torch.cos(math.pi * x) * torch.sin(math.pi * y)
        return u, v


# ══════════════════════════════════════════════════════════════════════════════
# 3. Lid-Driven Cavity Flow (2D steady incompressible N-S)
# ══════════════════════════════════════════════════════════════════════════════

class LidCavityLoss:
    """
    Loss functions for 2D steady lid-driven cavity flow.

    Governing equations (same as Navier-Stokes, ∂/∂t = 0):
        ∂u/∂x + ∂v/∂y = 0
        u∂u/∂x + v∂u/∂y = -∂p/∂x + (1/Re)∇²u
        u∂v/∂x + v∂v/∂y = -∂p/∂y + (1/Re)∇²v

    BCs:
        Top lid:   u=1, v=0
        All walls: u=0, v=0
    """

    def __init__(self, Re: float = 100.0):
        self.Re = Re
        self.nu = 1.0 / Re

    def pde_loss(
        self,
        model: nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        coords = torch.cat([x, y], dim=1)
        out = model(coords)
        u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]

        u_x = grad(u, x);  u_y = grad(u, y)
        v_x = grad(v, x);  v_y = grad(v, y)
        p_x = grad(p, x);  p_y = grad(p, y)
        u_xx = grad(u_x, x);  u_yy = grad(u_y, y)
        v_xx = grad(v_x, x);  v_yy = grad(v_y, y)

        r_cont  = u_x + v_y
        r_u_mom = u * u_x + v * u_y + p_x - self.nu * (u_xx + u_yy)
        r_v_mom = u * v_x + v * v_y + p_y - self.nu * (v_xx + v_yy)

        return torch.mean(r_cont**2 + r_u_mom**2 + r_v_mom**2)

    def bc_loss(
        self,
        model: nn.Module,
        x_top: torch.Tensor, y_top: torch.Tensor,
        x_walls: torch.Tensor, y_walls: torch.Tensor,
        U_lid: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        BC loss for lid-driven cavity.
        Returns (aggregate, per_point) for GBA weighting.
        """
        # Lid: u=U_lid, v=0
        coords_top = torch.cat([x_top, y_top], dim=1)
        out_top = model(coords_top)
        u_top, v_top = out_top[:, 0:1], out_top[:, 1:2]
        lid_err = (u_top - U_lid)**2 + v_top**2

        # All other walls: u=0, v=0
        coords_w = torch.cat([x_walls, y_walls], dim=1)
        out_w = model(coords_w)
        u_w, v_w = out_w[:, 0:1], out_w[:, 1:2]
        wall_err = u_w**2 + v_w**2

        per_point = torch.cat([lid_err.squeeze(1), wall_err.squeeze(1)], dim=0)
        return per_point.mean(), per_point
