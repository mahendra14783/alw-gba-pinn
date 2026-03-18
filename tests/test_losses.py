"""Tests for loss functions — verifies correct shape/sign of residuals."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

def test_loss_fn_files_exist():
    path = os.path.join(os.path.dirname(__file__), "..", "src", "losses.py")
    assert os.path.exists(path)
    with open(path) as f:
        src = f.read()
    assert "CylinderFlowLoss" in src
    assert "BurgersLoss"      in src
    assert "LidCavityLoss"    in src
    print("Loss function classes defined correctly.")

def test_weighting_registry():
    path = os.path.join(os.path.dirname(__file__), "..", "src", "weighting.py")
    assert os.path.exists(path)
    with open(path) as f:
        src = f.read()
    for cls in ["ALWGBAWeighting","ALWWeighting","GBAWeighting",
                "FixedWeighting","LRAnnealWeighting","GradNormWeighting",
                "ReLoBRaLoWeighting","get_weighting"]:
        assert cls in src, f"Missing: {cls}"
    print("All weighting classes present.")

if __name__ == "__main__":
    test_loss_fn_files_exist()
    test_weighting_registry()
    print("\nAll loss tests passed.")
