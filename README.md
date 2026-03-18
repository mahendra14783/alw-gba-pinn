# ALW-GBA PINN: Adaptive Loss Weighting with Gradient-Based Attention for Physics-Informed Neural Networks

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/paper-EAAI--25--14966-green.svg)](#citation)

Official implementation of:

> **An Adaptive Gradient-Attention Framework for Boundary Condition Enforcement in Physics-Informed Neural Networks for Computational Fluid Dynamics**
> Mahendra Singh Sisodia, Venkat Prasad Padhy
> *Engineering Applications of Artificial Intelligence*, 2025 (under review)

---

## Overview

This repository provides the complete PyTorch implementation of the **ALW-GBA PINN** framework, which combines:

- **Adaptive Loss Weighting (ALW)**: Dynamically adjusts the relative importance of PDE, boundary condition (BC), and initial condition (IC) loss terms using softmax-normalized gradient magnitudes. This amplifies the training signal from high-error, physics-critical regions rather than suppressing it (as in learning-rate annealing).
- **Gradient-Based Attention (GBA)**: Assigns per-point attention weights to individual boundary collocation points based on their gradient magnitudes, focusing optimization effort on the most-violated boundary locations.

The framework is validated on three benchmarks:
1. 2D incompressible flow past a circular cylinder at Re = 100 (unsteady Navier–Stokes)
2. 2D steady viscous Burgers equation
3. 2D lid-driven cavity flow at Re = 100

### Key Results

| Method | BC MSE (×10⁻³) | L₂ Error u (%) | Strouhal Number | Training Time |
|--------|---------------|----------------|-----------------|---------------|
| Fixed (λ_BC=10) | 5.0 | 8.2 | 0.150 | 40 min |
| LR-Anneal | 4.8 | 7.5 | 0.152 | 45 min |
| GradNorm | 4.6 | 7.2 | 0.153 | 48 min |
| ReLoBRaLo | 4.1 | 6.3 | 0.156 | 48 min |
| ALW only | 4.2 | 6.5 | 0.158 | 52 min |
| GBA only | 4.5 | 7.0 | 0.157 | 50 min |
| **ALW-GBA (ours, α=1.0)** | **3.5** | **4.2** | **0.160** | 60 min |
| CFD reference | — | — | 0.165 | — |

---

## Repository Structure

```
alw_gba_pinn/
├── README.md
├── LICENSE
├── requirements.txt
├── setup.py
│
├── configs/
│   ├── cylinder_flow.yaml        # Cylinder Re=100 config
│   ├── burgers.yaml              # 2D Burgers config
│   └── lid_driven_cavity.yaml   # Lid-driven cavity config
│
├── src/
│   ├── __init__.py
│   ├── model.py                  # MLP PINN architecture
│   ├── losses.py                 # PDE/BC/IC loss functions
│   ├── weighting.py              # ALW, GBA, ALW-GBA, baselines
│   ├── sampling.py               # Collocation point samplers
│   ├── trainer.py                # Training loop (all methods)
│   ├── metrics.py                # Evaluation metrics
│   └── visualization.py         # Plotting utilities
│
├── scripts/
│   ├── train_cylinder.py         # Train cylinder flow
│   ├── train_burgers.py          # Train Burgers equation
│   ├── train_lid_cavity.py       # Train lid-driven cavity
│   ├── evaluate.py               # Evaluate saved checkpoints
│   └── run_all_benchmarks.sh     # Run full paper experiments
│
├── tests/
│   ├── test_model.py
│   ├── test_losses.py
│   ├── test_weighting.py
│   └── test_sampling.py
│
├── notebooks/
│   ├── 01_cylinder_demo.ipynb
│   ├── 02_burgers_demo.ipynb
│   └── 03_lid_cavity_demo.ipynb
│
├── data/
│   └── ghia_reference/           # Ghia et al. 1982 centreline data
│       ├── u_centerline.csv
│       └── v_centerline.csv
│
└── results/
    └── figures/                  # Saved paper figures
```

---

## Installation

```bash
git clone https://github.com/<your-username>/alw-gba-pinn.git
cd alw-gba-pinn
pip install -r requirements.txt
pip install -e .
```

**Requirements:** Python 3.9+, PyTorch 2.0+, CUDA optional (CPU training supported).

---

## Quick Start

### Cylinder Flow (Re=100)
```bash
python scripts/train_cylinder.py --config configs/cylinder_flow.yaml --method alw_gba --alpha 1.0
```

### Burgers Equation
```bash
python scripts/train_burgers.py --config configs/burgers.yaml --method alw_gba
```

### Lid-Driven Cavity
```bash
python scripts/train_lid_cavity.py --config configs/lid_driven_cavity.yaml --method alw_gba
```

### Run All Baselines (Reproduce Paper Table)
```bash
bash scripts/run_all_benchmarks.sh
```

### Evaluate a Saved Checkpoint
```bash
python scripts/evaluate.py --checkpoint results/cylinder_alw_gba_alpha1.0/best_model.pt \
                           --problem cylinder --plot
```

---

## Method Details

### Adaptive Loss Weighting (ALW)

For each loss term $i \in \{\text{PDE}, \text{BC}, \text{IC}\}$, we compute the gradient norm:

$$g_i = \left\| \frac{\partial \mathcal{L}_i}{\partial \theta} \right\|$$

The adaptive weights are obtained via softmax normalization:

$$\lambda_i = \frac{\exp(\alpha g_i)}{\sum_j \exp(\alpha g_j)}$$

**Key property (Proposition 1):** $\lambda_i$ is a strictly increasing function of $g_i$ for all $\alpha > 0$. The update direction is provably biased toward the loss component with the largest gradient norm, which in boundary-dominated flow problems corresponds to the BC loss.

### Gradient-Based Attention (GBA)

For each boundary point $i$, a per-point attention weight is computed:

$$\lambda_i^{(\text{point})} = \frac{\exp(\alpha g_i)}{\sum_j \exp(\alpha g_j)}, \quad i \in \{1, \ldots, N_{\text{BC}}\}$$

This focuses training on boundary points with the largest gradient magnitudes — physically, those at flow separation regions and high-curvature locations.

### Comparison with Related Methods

| Method | Gradient philosophy | Spatial adaptivity | BC prioritization |
|--------|--------------------|--------------------|-------------------|
| LR-Anneal | Suppress | No | Implicit |
| GradNorm | Balance | No | Implicit |
| ReLoBRaLo | Equalize | No | Uniform |
| **ALW-GBA (ours)** | **Amplify** | **Point-wise** | **Explicit** |

---

## Reproducing Paper Results

All experiments were run with:
- Random seed: 42
- Hardware: NVIDIA RTX A4000 (16 GB VRAM)
- Framework: PyTorch 2.0, CUDA 12.1
- Full hyperparameter table: see `configs/`

```bash
# Reproduce Table 4 (cylinder flow, all methods)
bash scripts/run_all_benchmarks.sh --problem cylinder --seed 42

# Reproduce Table 5 (Burgers equation)
bash scripts/run_all_benchmarks.sh --problem burgers --seed 42

# Reproduce Table LDC (lid-driven cavity)
bash scripts/run_all_benchmarks.sh --problem lid_cavity --seed 42
```

---

## Citation

```bibtex
@article{sisodia2025alwgba,
  title   = {An Adaptive Gradient-Attention Framework for Boundary Condition Enforcement
             in Physics-Informed Neural Networks for Computational Fluid Dynamics},
  author  = {Sisodia, Mahendra Singh and Padhy, Venkat Prasad},
  journal = {Engineering Applications of Artificial Intelligence},
  year    = {2025},
  note    = {Under review, manuscript EAAI-25-14966}
}
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
