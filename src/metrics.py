"""
Evaluation metrics for PINN predictions.

Implements:
  - Relative L2 error
  - BC MSE / PDE MSE
  - Strouhal number (from lift signal FFT)
  - Lift and drag coefficients
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional


def relative_l2_error(
    pred: torch.Tensor,
    ref: torch.Tensor,
    eps: float = 1e-12,
) -> float:
    """Compute relative L2 error: ||pred - ref||_2 / ||ref||_2."""
    return (
        torch.norm(pred - ref) / (torch.norm(ref) + eps)
    ).item()


def bc_mse(
    u_pred: torch.Tensor,
    v_pred: torch.Tensor,
    u_bc:   torch.Tensor,
    v_bc:   torch.Tensor,
) -> float:
    """Boundary condition MSE."""
    return torch.mean(
        (u_pred - u_bc)**2 + (v_pred - v_bc)**2
    ).item()


def compute_strouhal(
    cl_signal: np.ndarray,
    dt: float,
    D: float = 1.0,
    U: float = 1.0,
) -> float:
    """
    Compute Strouhal number from lift coefficient time signal.

    Args:
        cl_signal: 1D array of CL values over time.
        dt:        Time step between samples.
        D:         Cylinder diameter.
        U:         Free-stream velocity.

    Returns:
        St = f * D / U where f is the dominant shedding frequency.
    """
    n   = len(cl_signal)
    fft = np.abs(np.fft.rfft(cl_signal - cl_signal.mean()))
    freqs = np.fft.rfftfreq(n, d=dt)
    # Ignore DC component
    fft[0]  = 0.0
    f_peak  = freqs[np.argmax(fft)]
    return float(f_peak * D / U)


def compute_force_coefficients(
    model,
    theta_pts: np.ndarray,
    t: float,
    R:   float = 0.5,
    rho: float = 1.0,
    U:   float = 1.0,
    D:   float = 1.0,
    device: str = "cpu",
) -> Tuple[float, float]:
    """
    Estimate lift (CL) and drag (CD) by integrating pressure over cylinder.

    Uses the pressure field predicted by the PINN at angle positions on the
    cylinder surface, applying the midpoint rule.

    Args:
        model:      PINN network.
        theta_pts:  Array of angles (radians) for integration.
        t:          Time snapshot.
        R, rho, U, D: Physical parameters.

    Returns:
        (CL, CD)
    """
    with torch.no_grad():
        x   = (R * np.cos(theta_pts)).astype(np.float32)
        y   = (R * np.sin(theta_pts)).astype(np.float32)
        t_a = np.full_like(x, t)

        coords = torch.tensor(
            np.stack([x, y, t_a], axis=1), device=device
        )
        out = model(coords)
        p   = out[:, 2].cpu().numpy()

    dtheta = theta_pts[1] - theta_pts[0]  # assume uniform spacing
    F_x = -np.sum(p * np.cos(theta_pts)) * R * dtheta
    F_y = -np.sum(p * np.sin(theta_pts)) * R * dtheta

    q   = 0.5 * rho * U**2 * D
    CD  = F_x / q
    CL  = F_y / q
    return float(CL), float(CD)


def compute_metrics(
    model,
    problem: str,
    device:  str,
    ref_data: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    Compute all paper metrics for a given problem.

    Args:
        model:    Trained PINN.
        problem:  'cylinder', 'burgers', or 'lid_cavity'.
        device:   Torch device string.
        ref_data: Optional dict of reference arrays.

    Returns:
        Dict of metric name → value.
    """
    metrics: Dict[str, float] = {}
    model.eval()

    if problem == "cylinder":
        metrics.update(_cylinder_metrics(model, device, ref_data))
    elif problem == "burgers":
        metrics.update(_burgers_metrics(model, device))
    elif problem == "lid_cavity":
        metrics.update(_lid_cavity_metrics(model, device, ref_data))

    model.train()
    return metrics


def _cylinder_metrics(model, device, ref_data):
    """Compute cylinder flow metrics at t=100."""
    from .sampling import CylinderFlowSampler
    sampler = CylinderFlowSampler(n_pde=5000, n_bc=500, n_ic=0, seed=999)
    x, y, t = sampler.sample_pde(device)

    with torch.no_grad():
        coords = torch.cat([x, y, t.zero_() + 100.0], dim=1)
        out    = model(coords)
        u_pred = out[:, 0].cpu().numpy()
        v_pred = out[:, 1].cpu().numpy()
        p_pred = out[:, 2].cpu().numpy()

    metrics = {}
    if ref_data is not None:
        metrics["l2_u"] = relative_l2_error(
            torch.tensor(u_pred), torch.tensor(ref_data["u"])
        )
        metrics["l2_v"] = relative_l2_error(
            torch.tensor(v_pred), torch.tensor(ref_data["v"])
        )
        metrics["l2_p"] = relative_l2_error(
            torch.tensor(p_pred), torch.tensor(ref_data["p"])
        )

    # CL, CD at t=100
    theta = np.linspace(0, 2*np.pi, 200, endpoint=False)
    CL, CD = compute_force_coefficients(model, theta, t=100.0, device=device)
    metrics["CL"] = CL
    metrics["CD"] = CD
    return metrics


def _burgers_metrics(model, device):
    """Compute Burgers L2 error against analytical solution."""
    x  = torch.linspace(0, 1, 100, device=device)
    y  = torch.linspace(0, 1, 100, device=device)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    coords = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)

    with torch.no_grad():
        out    = model(coords)
        u_pred = out[:, 0]
        v_pred = out[:, 1]

    import math
    u_exact = -torch.sin(math.pi * X.reshape(-1)) * torch.cos(math.pi * Y.reshape(-1))
    v_exact =  torch.cos(math.pi * X.reshape(-1)) * torch.sin(math.pi * Y.reshape(-1))

    return {
        "l2_u": relative_l2_error(u_pred, u_exact.to(device)),
        "l2_v": relative_l2_error(v_pred, v_exact.to(device)),
    }


def _lid_cavity_metrics(model, device, ref_data):
    """Compute lid-driven cavity L2 error against Ghia 1982 reference."""
    x  = torch.linspace(0, 1, 65, device=device)
    y  = torch.linspace(0, 1, 65, device=device)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    coords = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)

    with torch.no_grad():
        out    = model(coords)
        u_pred = out[:, 0].reshape(65, 65).cpu()
        v_pred = out[:, 1].reshape(65, 65).cpu()

    metrics = {}
    if ref_data is not None and "u" in ref_data:
        metrics["l2_u"] = relative_l2_error(u_pred, torch.tensor(ref_data["u"]))
        metrics["l2_v"] = relative_l2_error(v_pred, torch.tensor(ref_data["v"]))

    # Centreline profiles
    mid = 32  # index of x=0.5
    metrics["u_centerline_max_err"] = float(
        u_pred[mid, :].abs().max().item()
    )
    return metrics
