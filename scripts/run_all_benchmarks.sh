#!/usr/bin/env bash
# Run all methods on all three benchmark problems (reproduces paper tables).
# Usage: bash scripts/run_all_benchmarks.sh [--problem cylinder|burgers|lid_cavity] [--seed 42]
set -e
SEED=42
PROBLEM="all"

while [[ $# -gt 0 ]]; do
  case $1 in
    --seed) SEED="$2"; shift 2 ;;
    --problem) PROBLEM="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

METHODS=("fixed" "alw" "gba" "lr_anneal" "gradnorm" "relobralo" "alw_gba")

run_cylinder() {
  echo "=== CYLINDER FLOW ==="
  for M in "${METHODS[@]}"; do
    echo "--- Method: $M ---"
    EXTRA=""
    [[ "$M" == "fixed" ]] && EXTRA="--lambda_bc 10"
    python scripts/train_cylinder.py --method "$M" --alpha 1.0 \
      --seed "$SEED" --n_epochs 20000 $EXTRA
  done
}

run_burgers() {
  echo "=== BURGERS EQUATION ==="
  for M in "${METHODS[@]}"; do
    echo "--- Method: $M ---"
    python scripts/train_burgers.py --method "$M" --alpha 1.0 \
      --seed "$SEED" --n_epochs 20000
  done
}

run_lid_cavity() {
  echo "=== LID-DRIVEN CAVITY ==="
  for M in "${METHODS[@]}"; do
    echo "--- Method: $M ---"
    python scripts/train_lid_cavity.py --method "$M" --alpha 1.0 \
      --seed "$SEED" --n_epochs 20000
  done
}

[[ "$PROBLEM" == "all" || "$PROBLEM" == "cylinder"   ]] && run_cylinder
[[ "$PROBLEM" == "all" || "$PROBLEM" == "burgers"    ]] && run_burgers
[[ "$PROBLEM" == "all" || "$PROBLEM" == "lid_cavity" ]] && run_lid_cavity

echo ""
echo "All benchmarks complete. Results in results/"
