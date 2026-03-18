"""
PINN (Physics-Informed Neural Network) architecture.

A fully-connected MLP that maps (x, y, t) -> (u, v, p) for flow problems,
or (x, y) -> (u, v) for steady problems.

Paper architecture:
  - Input:  3 neurons  (x, y, t) or 2 neurons (x, y)
  - Hidden: 3 × 100 neurons, Tanh activation
  - Output: 3 neurons  (u, v, p) or 2 neurons (u, v)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple, List


class PINN(nn.Module):
    """
    Fully-connected PINN (multilayer perceptron).

    Maps spatial-temporal coordinates to flow variables.
    All inputs are normalized to [-1, 1] inside the network.

    Args:
        n_input:   Number of input dimensions (2 for steady, 3 for unsteady).
        n_output:  Number of output variables (2 or 3).
        n_hidden:  Number of neurons per hidden layer (default 100).
        n_layers:  Number of hidden layers (default 3).
        domain_bounds: Dict with keys 'x', 'y', 't' each being (min, max).
                       Used for input normalization.
        activation: Activation function ('tanh', 'swish', 'gelu').
        seed:       Random seed for reproducibility.
    """

    def __init__(
        self,
        n_input: int = 3,
        n_output: int = 3,
        n_hidden: int = 100,
        n_layers: int = 3,
        domain_bounds: Optional[dict] = None,
        activation: str = "tanh",
        seed: int = 42,
    ):
        super().__init__()
        torch.manual_seed(seed)

        self.n_input = n_input
        self.n_output = n_output
        self.domain_bounds = domain_bounds

        # ── Activation ────────────────────────────────────────────────────
        act_map = {
            "tanh": nn.Tanh,
            "swish": nn.SiLU,
            "gelu": nn.GELU,
        }
        if activation not in act_map:
            raise ValueError(f"Unknown activation '{activation}'. Choose from {list(act_map)}")
        Act = act_map[activation]

        # ── Network layers ────────────────────────────────────────────────
        layers: List[nn.Module] = []
        in_dim = n_input
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, n_hidden), Act()]
            in_dim = n_hidden
        layers.append(nn.Linear(n_hidden, n_output))
        self.net = nn.Sequential(*layers)

        # ── Weight initialization (Xavier uniform for Tanh) ───────────────
        self._init_weights()

        # ── Normalization bounds (registered as buffers for device compat) ─
        if domain_bounds is not None:
            keys = ['x', 'y', 't'] if n_input == 3 else ['x', 'y']
            lb = torch.tensor([domain_bounds[k][0] for k in keys], dtype=torch.float32)
            ub = torch.tensor([domain_bounds[k][1] for k in keys], dtype=torch.float32)
        else:
            lb = torch.zeros(n_input, dtype=torch.float32)
            ub = torch.ones(n_input, dtype=torch.float32)

        self.register_buffer('lb', lb)
        self.register_buffer('ub', ub)

    def _init_weights(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize inputs to [-1, 1] using domain bounds."""
        return 2.0 * (x - self.lb) / (self.ub - self.lb) - 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (N, n_input). Columns are (x, y) or (x, y, t).

        Returns:
            Output tensor of shape (N, n_output). Columns are (u, v) or (u, v, p).
        """
        x_norm = self.normalize(x)
        return self.net(x_norm)

    def predict_uvp(
        self, x: torch.Tensor, y: torch.Tensor, t: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, ...]:
        """
        Convenience wrapper: split coordinate inputs and return named outputs.

        Returns:
            (u, v, p) for 3-output networks, (u, v) for 2-output.
        """
        if t is not None:
            coords = torch.stack([x, y, t], dim=-1)
        else:
            coords = torch.stack([x, y], dim=-1)

        out = self(coords)
        if self.n_output == 3:
            return out[:, 0:1], out[:, 1:2], out[:, 2:3]
        else:
            return out[:, 0:1], out[:, 1:2]

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        return (
            f"PINN(n_input={self.n_input}, n_output={self.n_output}, "
            f"architecture={self.n_input}→"
            + "→".join(str(l.out_features) for l in self.net if isinstance(l, nn.Linear))
            + f", params={self.count_parameters():,})"
        )
