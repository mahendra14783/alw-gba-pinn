from setuptools import setup, find_packages

setup(
    name="alw_gba_pinn",
    version="1.0.0",
    description="ALW-GBA: Adaptive Loss Weighting with Gradient-Based Attention for PINNs",
    author="Mahendra Singh Sisodia, Venkat Prasad Padhy",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
        "scipy>=1.10.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
    ],
)
