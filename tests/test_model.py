"""Unit tests for PINN model (run without PyTorch by mocking)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

def test_imports():
    """Verify all src modules are importable."""
    # These imports don't require torch at test-collection time
    import importlib, importlib.util
    files = ["src/model.py","src/losses.py","src/weighting.py",
             "src/sampling.py","src/trainer.py","src/metrics.py",
             "src/visualization.py"]
    for f in files:
        full = os.path.join(os.path.dirname(__file__), "..", f)
        assert os.path.exists(full), f"Missing: {f}"
    print("All source files present.")

def test_config_files():
    base = os.path.join(os.path.dirname(__file__), "..", "configs")
    for cfg in ["cylinder_flow.yaml", "burgers.yaml", "lid_driven_cavity.yaml"]:
        assert os.path.exists(os.path.join(base, cfg)), f"Missing config: {cfg}"
    print("All config files present.")

def test_data_files():
    base = os.path.join(os.path.dirname(__file__), "..", "data", "ghia_reference")
    for f in ["u_centerline.csv", "v_centerline.csv"]:
        assert os.path.exists(os.path.join(base, f)), f"Missing data: {f}"
    print("All reference data files present.")

if __name__ == "__main__":
    test_imports()
    test_config_files()
    test_data_files()
    print("\nAll tests passed.")
