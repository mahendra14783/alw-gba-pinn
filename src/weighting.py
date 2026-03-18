"""
Loss weighting strategies for PINNs.

Implemented methods:
  1. FixedWeighting        - static λ_PDE, λ_BC, λ_IC
  2. ALWWeighting          - Adaptive Loss Weighting (term-level gradient attention)
  3. GBAWeighting          - Gradient-Based Attention (per-point boundary weighting)
  4. ALWGBAWeighting       - Combined ALW + GBA (proposed method)
  5. LRAnnealWeighting     - Learning-rate annealing (Wang et al. 2021)
  6. GradNormWeighting     - GradNorm (Chen et al. 2018)
  7. ReLoBRaLoWeighting    - ReLoBRaLo (Bischof & Kraus 2025)

All classes expose a common interface:
    weights = strategy.compute_weights(losses_dict, model)
    weighted_loss = strategy.weighted_total(losses_dict, model)
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
from collections import deque


# ══════════════════════════════════════════════════════════════════════════════
# Helper: compute gradient norm of a scalar loss w.r.t. all model parameters
# ══════════════════════════════════════════════════════════════════════════════

def _gradient_norm(
    loss: torch.Tensor,
    model: nn.Module,
    retain_graph: bool = True,
) -> torch.Tensor:
    """
    Compute ||∂loss/∂θ||₂ for all trainable parameters θ.

    Args:
        loss:         Scalar loss tensor (requires_grad must be True upstream).
        model:        Neural network whose parameters are differentiated.
        retain_graph: Keep computation graph (needed for multiple backward calls).

    Returns:
        Scalar tensor: the Frobenius norm of the full gradient vector.
    """
    grads = torch.autograd.grad(
        loss,
        model.parameters(),
        create_graph=False,
        retain_graph=retain_graph,
        allow_unused=True,
    )
    # Replace None gradients (unused params) with zeros
    grad_flat = torch.cat([
        g.reshape(-1) if g is not None else torch.zeros(p.numel(), device=loss.device)
        for g, p in zip(grads, model.parameters())
    ])
    return torch.norm(grad_flat)


def _per_point_gradient_norms(
    per_point_losses: torch.Tensor,
    model: nn.Module,
    retain_graph: bool = True,
) -> torch.Tensor:
    """
    Compute per-point gradient norms for GBA.

    For efficiency, we compute the gradient of the *sum* of each individual
    point loss and approximate the per-point norm by vectorized jacobian tricks.
    In practice for moderate N_BC, we batch the computation.

    Args:
        per_point_losses: Tensor of shape (N,) — individual squared errors.
        model:            Neural network.

    Returns:
        Tensor of shape (N,) — gradient norm for each boundary point.
    """
    N = per_point_losses.shape[0]
    norms = torch.zeros(N, device=per_point_losses.device)

    # Compute gradient norms in mini-batches to control memory
    batch_size = min(50, N)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch_sum = per_point_losses[start:end].sum()
        grads = torch.autograd.grad(
            batch_sum, model.parameters(),
            create_graph=False,
            retain_graph=True,
            allow_unused=True,
        )
        norm = torch.norm(torch.cat([
            g.reshape(-1) if g is not None else
            torch.zeros(p.numel(), device=batch_sum.device)
            for g, p in zip(grads, model.parameters())
        ]))
        # Assign uniform norm to this batch (approximation)
        norms[start:end] = norm / (end - start)

    return norms


# ══════════════════════════════════════════════════════════════════════════════
# 1. Fixed Weighting (baseline)
# ══════════════════════════════════════════════════════════════════════════════

class FixedWeighting:
    """
    Standard fixed-weight PINN.

    L_total = λ_PDE * L_PDE + λ_BC * L_BC + λ_IC * L_IC

    Common choice: λ_BC=10, λ_PDE=λ_IC=1.
    """

    def __init__(
        self,
        lambda_pde: float = 1.0,
        lambda_bc: float = 10.0,
        lambda_ic: float = 1.0,
    ):
        self.weights = {
            "pde": torch.tensor(lambda_pde),
            "bc":  torch.tensor(lambda_bc),
            "ic":  torch.tensor(lambda_ic),
        }

    def compute_weights(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = next(model.parameters()).device
        return {k: v.to(device) for k, v in self.weights.items()}

    def weighted_total(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        w = self.compute_weights(losses, model, per_point_bc)
        total = sum(w[k] * losses[k] for k in losses if k in w)
        return total, w


# ══════════════════════════════════════════════════════════════════════════════
# 2. ALW: Adaptive Loss Weighting (term-level)
# ══════════════════════════════════════════════════════════════════════════════

class ALWWeighting:
    """
    Adaptive Loss Weighting (proposed, term-level component).

    For each loss term i, computes g_i = ||∂L_i/∂θ||₂.
    Adaptive weights via softmax: λ_i = exp(α·g_i) / Σ_j exp(α·g_j).

    Theoretical property (Proposition 1):
        λ_i is a strictly increasing function of g_i for α>0.
        The total loss gradient is provably biased toward the
        term with the largest individual gradient norm.
    """

    def __init__(self, alpha: float = 1.0):
        """
        Args:
            alpha: Temperature parameter controlling sharpness.
                   α=0 → uniform weights (standard PINN).
                   α→∞ → winner-takes-all (only max-gradient term updated).
                   α=1.0 is the recommended default.
        """
        self.alpha = alpha

    def compute_weights(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute softmax-weighted adaptive loss weights.

        Args:
            losses: Dict with keys 'pde', 'bc', 'ic' (or subset for steady problems).
            model:  PINN network (for gradient computation).

        Returns:
            Dict of weights with same keys as losses.
        """
        keys = list(losses.keys())
        norms = []
        for i, key in enumerate(keys):
            retain = (i < len(keys) - 1)  # retain graph except for last
            g = _gradient_norm(losses[key], model, retain_graph=True)
            norms.append(g)

        g_tensor = torch.stack(norms)

        # Numerically stable softmax
        g_shifted = g_tensor - g_tensor.max()
        exp_vals  = torch.exp(self.alpha * g_shifted)
        weights   = exp_vals / exp_vals.sum()

        return {k: weights[i] for i, k in enumerate(keys)}

    def weighted_total(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        w = self.compute_weights(losses, model, per_point_bc)
        total = sum(w[k] * losses[k] for k in losses)
        return total, w


# ══════════════════════════════════════════════════════════════════════════════
# 3. GBA: Gradient-Based Attention (per-point boundary weighting)
# ══════════════════════════════════════════════════════════════════════════════

class GBAWeighting:
    """
    Gradient-Based Attention for per-point boundary condition weighting.

    Computes per-point gradient norms for boundary collocation points,
    then reweights the BC loss using softmax-normalized attention weights.

    This is the spatial attention component of the ALW-GBA framework.
    """

    def __init__(self, alpha: float = 1.0, lambda_pde: float = 1.0, lambda_ic: float = 1.0):
        self.alpha = alpha
        self.lambda_pde = lambda_pde
        self.lambda_ic  = lambda_ic

    def compute_bc_attention(
        self,
        per_point_losses: torch.Tensor,
        model: nn.Module,
    ) -> torch.Tensor:
        """
        Compute per-point attention weights for boundary points.

        Args:
            per_point_losses: Shape (N_BC,), individual squared BC errors.
            model:            PINN network.

        Returns:
            attention_weights: Shape (N_BC,), summing to 1.
        """
        g = _per_point_gradient_norms(per_point_losses, model)
        g_shifted = g - g.max()
        exp_vals  = torch.exp(self.alpha * g_shifted)
        return exp_vals / exp_vals.sum()

    def weighted_bc_loss(
        self,
        per_point_losses: torch.Tensor,
        model: nn.Module,
    ) -> torch.Tensor:
        """Return attention-weighted boundary loss."""
        attn = self.compute_bc_attention(per_point_losses, model)
        return (attn * per_point_losses).sum()

    def compute_weights(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = next(model.parameters()).device
        return {
            "pde": torch.tensor(self.lambda_pde, device=device),
            "bc":  torch.tensor(1.0, device=device),
            "ic":  torch.tensor(self.lambda_ic,  device=device),
        }

    def weighted_total(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        w = self.compute_weights(losses, model)

        # Replace aggregate BC loss with attention-weighted version
        if per_point_bc is not None:
            bc_loss = self.weighted_bc_loss(per_point_bc, model)
        else:
            bc_loss = losses["bc"]

        total = w["pde"] * losses["pde"] + bc_loss
        if "ic" in losses:
            total = total + w["ic"] * losses["ic"]
        return total, w


# ══════════════════════════════════════════════════════════════════════════════
# 4. ALW-GBA: Combined Adaptive Loss Weighting + Gradient-Based Attention
#    (PROPOSED METHOD)
# ══════════════════════════════════════════════════════════════════════════════

class ALWGBAWeighting:
    """
    Combined ALW + GBA weighting — the proposed method.

    Two-level gradient-based adaptation:
      LEVEL 1 (ALW, term-level):
        Compute gradient norms g_i for PDE, BC, IC loss terms.
        Assign term-level weights λ_i = softmax(α · g_i).

      LEVEL 2 (GBA, point-level):
        Within the BC loss, compute per-point gradient norms.
        Reweight individual boundary collocation points by
        softmax-normalized attention weights.

    The combined BC loss term becomes:
        L_BC_weighted = λ_BC · Σ_i attn_i · (u_i² + v_i²)

    where λ_BC comes from ALW (term-level) and attn_i from GBA (point-level).
    """

    def __init__(self, alpha: float = 1.0):
        """
        Args:
            alpha: Shared temperature parameter for both ALW and GBA softmax.
                   α=1.0 is recommended (see Appendix B of paper).
        """
        self.alpha  = alpha
        self._alw   = ALWWeighting(alpha=alpha)
        self._gba   = GBAWeighting(alpha=alpha)

    def compute_weights(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Returns ALW term-level weights."""
        return self._alw.compute_weights(losses, model)

    def weighted_total(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute fully weighted total loss.

        Algorithm (per training iteration):
          1. Three auxiliary backward passes to compute g_PDE, g_BC, g_IC.
             Parameters are NOT updated during these passes.
          2. Softmax normalization → term weights λ_i.
          3. If per_point_bc provided: compute GBA attention weights.
          4. One final backward pass on the weighted total loss → parameter update.

        Args:
            losses:        Dict with 'pde', 'bc', 'ic' scalar losses.
            model:         PINN network.
            per_point_bc:  Per-point BC squared errors, shape (N_BC,).
                           If None, falls back to ALW-only (no GBA).

        Returns:
            (total_loss, weights_dict)
        """
        # ── Step 1-2: ALW term-level weights ──────────────────────────────
        term_weights = self._alw.compute_weights(losses, model)
        lambda_bc    = term_weights["bc"]

        # ── Step 3: GBA per-point attention (if available) ────────────────
        if per_point_bc is not None and len(per_point_bc) > 0:
            bc_attn = self._gba.compute_bc_attention(per_point_bc, model)
            bc_loss_weighted = lambda_bc * (bc_attn * per_point_bc).sum()
        else:
            bc_loss_weighted = lambda_bc * losses["bc"]

        # ── Step 4: Assemble total loss ────────────────────────────────────
        total = term_weights["pde"] * losses["pde"] + bc_loss_weighted
        if "ic" in losses:
            total = total + term_weights["ic"] * losses["ic"]

        return total, term_weights


# ══════════════════════════════════════════════════════════════════════════════
# 5. Learning-Rate Annealing (Wang et al. 2021) — Baseline
# ══════════════════════════════════════════════════════════════════════════════

class LRAnnealWeighting:
    """
    Learning-rate annealing for PINNs (Wang et al. 2021).

    Adjusts weights *inversely* proportional to gradient norms:
        λ_i ← (1 - β) * λ_i + β * (max_j g_j / g_i)

    This suppresses high-gradient terms to prevent gradient explosion,
    which is the opposite philosophy to ALW.
    """

    def __init__(self, beta: float = 0.9):
        """
        Args:
            beta: EMA smoothing factor (0.9 in original paper).
        """
        self.beta = beta
        self._weights: Optional[Dict[str, float]] = None

    def compute_weights(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        keys   = list(losses.keys())
        device = next(model.parameters()).device

        norms = {k: _gradient_norm(losses[k], model, retain_graph=True).item() for k in keys}
        max_norm = max(norms.values()) + 1e-12

        if self._weights is None:
            self._weights = {k: 1.0 for k in keys}

        for k in keys:
            hat_lambda = max_norm / (norms[k] + 1e-12)
            self._weights[k] = (
                (1 - self.beta) * self._weights[k] + self.beta * hat_lambda
            )

        return {k: torch.tensor(self._weights[k], device=device) for k in keys}

    def weighted_total(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        w = self.compute_weights(losses, model)
        total = sum(w[k] * losses[k] for k in losses)
        return total, w


# ══════════════════════════════════════════════════════════════════════════════
# 6. GradNorm (Chen et al. 2018) — Baseline
# ══════════════════════════════════════════════════════════════════════════════

class GradNormWeighting:
    """
    GradNorm: Gradient normalization for adaptive loss balancing (Chen et al. 2018).

    Maintains equal gradient norms across all loss terms.
    """

    def __init__(self, alpha_gn: float = 1.5, lr: float = 0.025):
        """
        Args:
            alpha_gn: Asymmetry parameter (1.5 from original paper).
            lr:       Learning rate for weight updates.
        """
        self.alpha_gn  = alpha_gn
        self.lr        = lr
        self._log_w:   Optional[Dict] = None
        self._L0:      Optional[Dict] = None

    def compute_weights(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        keys   = list(losses.keys())
        device = next(model.parameters()).device

        if self._log_w is None:
            self._log_w = {k: torch.zeros(1, device=device, requires_grad=False) for k in keys}
            self._L0    = {k: losses[k].item() for k in keys}

        w = {k: torch.exp(self._log_w[k]) for k in keys}

        # Gradient norms
        norms = {k: _gradient_norm(w[k] * losses[k], model, retain_graph=True) for k in keys}
        mean_norm = sum(norms.values()) / len(norms)

        # Relative loss progress
        r = {k: (losses[k].item() / (self._L0[k] + 1e-12)) for k in keys}
        mean_r = sum(r.values()) / len(r)

        for k in keys:
            target = (mean_norm * (r[k] / (mean_r + 1e-12)) ** self.alpha_gn).detach()
            grad_loss = torch.abs(norms[k] - target)
            self._log_w[k] = self._log_w[k] - self.lr * grad_loss.detach()

        return {k: w[k].detach() for k in keys}

    def weighted_total(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        w = self.compute_weights(losses, model)
        total = sum(w[k] * losses[k] for k in losses)
        return total, w


# ══════════════════════════════════════════════════════════════════════════════
# 7. ReLoBRaLo (Bischof & Kraus 2025) — Baseline
# ══════════════════════════════════════════════════════════════════════════════

class ReLoBRaLoWeighting:
    """
    Relative Loss Balancing with Random Lookback (ReLoBRaLo).
    Bischof & Kraus (2025), doi: 10.1016/j.cma.2025.117914.

    Uses exponential moving averages of relative loss progress to
    equalize gradient contributions across objectives.
    """

    def __init__(
        self,
        alpha: float = 0.999,
        beta: float = 0.999,
        tau: float = 0.0,
        rho: float = 0.99,
    ):
        self.alpha = alpha
        self.beta  = beta
        self.tau   = tau
        self.rho   = rho
        self._L_hat:  Optional[Dict] = None
        self._lambda: Optional[Dict] = None
        self._step = 0

    def compute_weights(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        keys   = list(losses.keys())
        device = next(model.parameters()).device
        n      = len(keys)

        if self._L_hat is None:
            self._L_hat  = {k: losses[k].detach().item() for k in keys}
            self._lambda = {k: torch.ones(1, device=device) / n for k in keys}

        # Random lookback: occasionally reset L_hat
        if torch.rand(1).item() > self.rho:
            for k in keys:
                self._L_hat[k] = losses[k].detach().item()

        # Relative progress
        r = {k: losses[k].detach().item() / (self._L_hat[k] + 1e-12) for k in keys}
        r_tensor = torch.tensor([r[k] for k in keys], device=device)

        # EMA of relative loss
        weights = torch.softmax(-self.alpha * r_tensor, dim=0)

        for i, k in enumerate(keys):
            self._lambda[k] = weights[i:i+1]

        self._step += 1
        return {k: self._lambda[k].detach() for k in keys}

    def weighted_total(
        self,
        losses: Dict[str, torch.Tensor],
        model: nn.Module,
        per_point_bc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        w = self.compute_weights(losses, model)
        total = sum(w[k] * losses[k] for k in losses)
        return total, w


# ══════════════════════════════════════════════════════════════════════════════
# Factory: get weighting strategy by name
# ══════════════════════════════════════════════════════════════════════════════

def get_weighting(name: str, alpha: float = 1.0, **kwargs):
    """
    Factory function for weighting strategies.

    Args:
        name:  One of 'fixed', 'alw', 'gba', 'alw_gba',
               'lr_anneal', 'gradnorm', 'relobralo'.
        alpha: Temperature parameter (for softmax-based methods).

    Returns:
        Weighting strategy instance.
    """
    name = name.lower().replace("-", "_")
    registry = {
        "fixed":      lambda: FixedWeighting(**kwargs),
        "alw":        lambda: ALWWeighting(alpha=alpha),
        "gba":        lambda: GBAWeighting(alpha=alpha),
        "alw_gba":    lambda: ALWGBAWeighting(alpha=alpha),
        "lr_anneal":  lambda: LRAnnealWeighting(**kwargs),
        "gradnorm":   lambda: GradNormWeighting(**kwargs),
        "relobralo":  lambda: ReLoBRaLoWeighting(**kwargs),
    }
    if name not in registry:
        raise ValueError(
            f"Unknown weighting method '{name}'. "
            f"Choose from: {list(registry.keys())}"
        )
    return registry[name]()
