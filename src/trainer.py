"""
Training loop for ALW-GBA PINN.

Implements the paper's Algorithm 1:
  For each epoch:
    1. Sample/reuse collocation points.
    2. Compute L_PDE, L_BC (aggregate + per-point), L_IC.
    3. Three auxiliary backward passes → gradient norms g_i (ALW).
       Parameters held fixed; retain_graph=True.
    4. Compute attention weights (GBA) from per-point BC errors.
    5. Assemble weighted total loss.
    6. One forward+backward → Adam update.
    7. Log metrics; checkpoint best model.
"""

import os
import time
import json
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, Optional, Callable, List
from tqdm import tqdm

from .model import PINN
from .weighting import get_weighting
from .metrics import compute_metrics


class Trainer:
    """
    Generic trainer for all benchmark problems.

    Args:
        model:         PINN instance.
        loss_fn:       Loss function object (CylinderFlowLoss, BurgersLoss,
                       or LidCavityLoss).
        sampler:       Point sampler object (CylinderFlowSampler etc.).
        method:        Weighting method name ('alw_gba', 'fixed', etc.).
        alpha:         Softmax temperature (for ALW/GBA/ALW-GBA).
        lr:            Adam learning rate (default 0.01).
        n_epochs:      Total training epochs (default 20000).
        resample_freq: Resample collocation points every N epochs (0=never).
        device:        'cuda' or 'cpu'.
        save_dir:      Directory for checkpoints and logs.
        log_freq:      Print/log every N epochs.
        val_split:     Fraction of collocation points held for validation (0-1).
        seed:          Random seed.
    """

    def __init__(
        self,
        model:         PINN,
        loss_fn,
        sampler,
        method:        str   = "alw_gba",
        alpha:         float = 1.0,
        lr:            float = 0.01,
        n_epochs:      int   = 20000,
        resample_freq: int   = 0,
        device:        str   = "cpu",
        save_dir:      str   = "results",
        log_freq:      int   = 500,
        val_split:     float = 0.1,
        seed:          int   = 42,
        use_scheduler: bool  = False,
        **weighting_kwargs,
    ):
        self.model         = model.to(device)
        self.loss_fn       = loss_fn
        self.sampler       = sampler
        self.method        = method
        self.device        = device
        self.n_epochs      = n_epochs
        self.resample_freq = resample_freq
        self.save_dir      = save_dir
        self.log_freq      = log_freq
        self.val_split     = val_split
        self.seed          = seed

        # Weighting strategy
        self.weighting = get_weighting(method, alpha=alpha, **weighting_kwargs)

        # Optimizer
        self.optimizer = Adam(model.parameters(), lr=lr)
        self.scheduler = (
            CosineAnnealingLR(self.optimizer, T_max=n_epochs, eta_min=lr * 0.01)
            if use_scheduler else None
        )

        # History logs
        self.history: Dict[str, List[float]] = {
            "epoch":        [],
            "loss_total":   [],
            "loss_pde":     [],
            "loss_bc":      [],
            "loss_ic":      [],
            "lambda_pde":   [],
            "lambda_bc":    [],
            "lambda_ic":    [],
            "val_loss":     [],
            "wall_time":    [],
        }

        os.makedirs(save_dir, exist_ok=True)
        self._best_bc_mse = float("inf")
        self._best_epoch  = 0

    # ── Main training loop ────────────────────────────────────────────────────

    def train(self) -> Dict[str, List[float]]:
        """
        Run the full training loop.

        Returns:
            history dict with all logged quantities.
        """
        torch.manual_seed(self.seed)
        t_start = time.time()

        # Initial point sampling
        points = self.sampler.sample_all(self.device)
        val_points = self._split_validation(points)

        print(f"\n{'='*60}")
        print(f" Method: {self.method.upper()}")
        print(f" Model:  {self.model}")
        print(f" Device: {self.device}")
        print(f"{'='*60}\n")

        pbar = tqdm(range(1, self.n_epochs + 1), desc=f"{self.method}", ncols=100)
        for epoch in pbar:

            # Optional resampling
            if self.resample_freq > 0 and epoch % self.resample_freq == 0:
                points    = self.sampler.sample_all(self.device)
                val_points = self._split_validation(points)

            # ── Forward pass: compute all individual losses ────────────────
            self.optimizer.zero_grad()
            losses, per_point_bc = self._compute_losses(points)

            # ── Weighting + backward ───────────────────────────────────────
            total_loss, weights = self.weighting.weighted_total(
                losses, self.model, per_point_bc
            )

            # ── Parameter update ───────────────────────────────────────────
            # Zero gradients again (auxiliary backward passes in weighting
            # may have accumulated gradients).
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            # ── Logging ───────────────────────────────────────────────────
            if epoch % self.log_freq == 0 or epoch == 1:
                val_loss = self._validation_loss(val_points)
                self._log(epoch, total_loss, losses, weights, val_loss, time.time() - t_start)
                self._save_best(epoch, losses["bc"].item())
                pbar.set_postfix({
                    "total": f"{total_loss.item():.3e}",
                    "bc":    f"{losses['bc'].item():.3e}",
                    "λ_bc":  f"{weights.get('bc', torch.tensor(0.0)).item():.3f}",
                })

        # ── Final save ────────────────────────────────────────────────────
        self._save_checkpoint(self.n_epochs, suffix="final")
        self._save_history()
        total_time = time.time() - t_start
        print(f"\nTraining complete in {total_time/60:.1f} min. "
              f"Best BC MSE: {self._best_bc_mse:.4e} at epoch {self._best_epoch}.")
        return self.history

    # ── Loss computation (problem-specific) ──────────────────────────────────

    def _compute_losses(self, points) -> tuple:
        """
        Compute PDE / BC / IC losses for the current problem type.
        Dispatches to the correct loss_fn method.

        Returns:
            (losses_dict, per_point_bc_tensor)
        """
        from .losses import CylinderFlowLoss, BurgersLoss, LidCavityLoss

        if isinstance(self.loss_fn, CylinderFlowLoss):
            return self._cylinder_losses(points)
        elif isinstance(self.loss_fn, BurgersLoss):
            return self._burgers_losses(points)
        elif isinstance(self.loss_fn, LidCavityLoss):
            return self._lid_cavity_losses(points)
        else:
            raise TypeError(f"Unknown loss_fn type: {type(self.loss_fn)}")

    def _cylinder_losses(self, points):
        x_p, y_p, t_p = points["pde"]
        x_c, y_c, t_c = points["cyl"]
        x_i, y_i, t_i = points["inlet"]
        x_w, y_w, t_w = points["walls"]
        x_ic,y_ic,t_ic= points["ic"]

        pde_loss, _ = self.loss_fn.pde_loss(self.model, x_p, y_p, t_p)
        bc_agg, bc_pp = self.loss_fn.bc_loss(
            self.model,
            x_c, y_c, t_c,
            x_i, y_i, t_i,
            x_w, y_w, t_w,
        )
        ic_loss = self.loss_fn.ic_loss(self.model, x_ic, y_ic, t_ic)
        return {"pde": pde_loss, "bc": bc_agg, "ic": ic_loss}, bc_pp

    def _burgers_losses(self, points):
        x_p, y_p = points["pde"]
        x_b, y_b = points["bc"]
        pde_loss = self.loss_fn.pde_loss(self.model, x_p, y_p)
        bc_agg, bc_pp = self.loss_fn.bc_loss(self.model, x_b, y_b)
        return {"pde": pde_loss, "bc": bc_agg}, bc_pp

    def _lid_cavity_losses(self, points):
        x_p, y_p  = points["pde"]
        x_l, y_l  = points["lid"]
        x_w, y_w  = points["walls"]
        pde_loss  = self.loss_fn.pde_loss(self.model, x_p, y_p)
        bc_agg, bc_pp = self.loss_fn.bc_loss(
            self.model, x_l, y_l, x_w, y_w
        )
        return {"pde": pde_loss, "bc": bc_agg}, bc_pp

    # ── Validation ────────────────────────────────────────────────────────────

    def _split_validation(self, points) -> dict:
        """Hold out val_split fraction of PDE points for validation."""
        if self.val_split <= 0:
            return {}
        key = "pde"
        if key not in points:
            return {}
        coords = points[key]
        N_val = max(1, int(len(coords[0]) * self.val_split))
        return {key: tuple(c[-N_val:] for c in coords)}

    def _validation_loss(self, val_points) -> float:
        if not val_points:
            return 0.0
        with torch.no_grad():
            x, y = val_points["pde"][0], val_points["pde"][1]
            t = val_points["pde"][2] if len(val_points["pde"]) > 2 else None
            if t is not None:
                coords = torch.cat([x, y, t], dim=1)
            else:
                coords = torch.cat([x, y], dim=1)
            out = self.model(coords)
        return out.abs().mean().item()

    # ── Logging helpers ───────────────────────────────────────────────────────

    def _log(self, epoch, total_loss, losses, weights, val_loss, elapsed):
        def _v(d, k):
            return d[k].item() if k in d else 0.0

        self.history["epoch"].append(epoch)
        self.history["loss_total"].append(total_loss.item())
        self.history["loss_pde"].append(_v(losses, "pde"))
        self.history["loss_bc"].append(_v(losses, "bc"))
        self.history["loss_ic"].append(_v(losses, "ic"))
        self.history["lambda_pde"].append(_v(weights, "pde"))
        self.history["lambda_bc"].append(_v(weights, "bc"))
        self.history["lambda_ic"].append(_v(weights, "ic"))
        self.history["val_loss"].append(val_loss)
        self.history["wall_time"].append(elapsed)

    def _save_best(self, epoch, bc_mse):
        if bc_mse < self._best_bc_mse:
            self._best_bc_mse = bc_mse
            self._best_epoch  = epoch
            self._save_checkpoint(epoch, suffix="best")

    def _save_checkpoint(self, epoch, suffix=""):
        path = os.path.join(self.save_dir, f"model_{self.method}_{suffix}.pt")
        torch.save({
            "epoch":      epoch,
            "state_dict": self.model.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "bc_mse":     self._best_bc_mse,
        }, path)

    def _save_history(self):
        path = os.path.join(self.save_dir, f"history_{self.method}.json")
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
