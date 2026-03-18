"""Tests for sampling utilities."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

def test_lhs_coverage():
    """LHS should produce exactly one sample per interval per dimension."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__),"..","src"))
    # Import just the numpy-based LHS function
    import importlib.util, types
    spec = importlib.util.spec_from_file_location(
        "sampling",
        os.path.join(os.path.dirname(__file__),"..","src","sampling.py")
    )
    # We only need _lhs; mock torch to avoid import error
    import unittest.mock as mock
    with mock.patch.dict("sys.modules", {"torch": mock.MagicMock()}):
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pts = mod._lhs(n=100, d=2, seed=42)

    assert pts.shape == (100, 2), f"Expected (100,2), got {pts.shape}"
    assert pts.min() >= 0.0
    assert pts.max() <= 1.0

    # Each dimension: exactly one sample in each [k/n, (k+1)/n) interval
    for d in range(2):
        bins = np.floor(pts[:, d] * 100).astype(int)
        assert len(np.unique(bins)) == 100, "LHS not covering all intervals"
    print("LHS coverage test passed.")

def test_ghia_reference_data():
    for fn in ["u_centerline.csv","v_centerline.csv"]:
        path = os.path.join(os.path.dirname(__file__),"..","data","ghia_reference",fn)
        assert os.path.exists(path), f"Missing: {fn}"
        data = np.loadtxt(path, delimiter=",", skiprows=1)
        assert data.shape[1] == 2, f"Expected 2 columns in {fn}"
    print("Ghia reference data loaded correctly.")

if __name__ == "__main__":
    test_lhs_coverage()
    test_ghia_reference_data()
    print("\nAll sampling tests passed.")
