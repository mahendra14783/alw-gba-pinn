"""
ALW-GBA PINN: Adaptive Loss Weighting with Gradient-Based Attention
for Physics-Informed Neural Networks.

Paper: "An Adaptive Gradient-Attention Framework for Boundary Condition
Enforcement in Physics-Informed Neural Networks for Computational Fluid Dynamics"
"""
from .model import PINN
from .weighting import ALWGBAWeighting, ALWWeighting, GBAWeighting
from .trainer import Trainer
from .losses import CylinderFlowLoss, BurgersLoss, LidCavityLoss

__all__ = [
    "PINN",
    "ALWGBAWeighting", "ALWWeighting", "GBAWeighting",
    "Trainer",
    "CylinderFlowLoss", "BurgersLoss", "LidCavityLoss",
]
