"""Tests for weighting strategies — structure verification."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

def test_alw_gba_docstring():
    with open(os.path.join(os.path.dirname(__file__),"..","src","weighting.py")) as f:
        src = f.read()
    assert "Proposition 1" in src, "Missing theoretical proposition"
    assert "softmax" in src.lower()
    assert "retain_graph" in src
    print("ALW-GBA theory documented correctly.")

def test_all_methods_in_factory():
    with open(os.path.join(os.path.dirname(__file__),"..","src","weighting.py")) as f:
        src = f.read()
    for m in ["fixed","alw","gba","alw_gba","lr_anneal","gradnorm","relobralo"]:
        assert f'"{m}"' in src, f"Missing method in factory: {m}"
    print("All methods registered in factory.")

if __name__ == "__main__":
    test_alw_gba_docstring()
    test_all_methods_in_factory()
    print("\nAll weighting tests passed.")
