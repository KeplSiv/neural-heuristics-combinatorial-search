#!/usr/bin/env bash
# One-command reproduction of the headline results, on a laptop CPU.
# Total wall-clock: ~1.5-2 h (training is minutes; benchmarks dominate).
# Requires: python3 with venv module. Creates ./venv locally.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x venv/bin/python ]; then
  python3 -m venv venv
  venv/bin/pip install -q numpy RubikTwoPhase kociemba
fi
PY=venv/bin/python

echo "== 1/6 engine self-test =="
$PY cube_np.py

echo "== 2/6 train baseline heuristic (saturates ~iter 1000; ~10 min) =="
$PY davi_train.py 1200

echo "== 3/6 variance-reduced polish (double-estimator + TTA-4; ~25 min) =="
$PY davi2_train.py 2000 --double --tta=4

echo "== 4/6 build endgame tablebase (10 s) =="
$PY -c "import bidir_solve; bidir_solve.build_perimeter(6)"

echo "== 5/6 benchmark, speed config (n=30/depth; ~25 min) =="
$PY benchmark.py perim --perim=6 --width=4096 --ckpt=runs2_dt4/ckpt_latest.npz --tag=repro_w4096

echo "== 6/6 benchmark, quality config (deep rows; ~10 min) =="
$PY benchmark.py perim --perim=6 --width=16384 --n=15 --depths=25,30 --ckpt=runs2_dt4/ckpt_latest.npz --tag=repro_w16384

echo
echo "Done. Results in runs/bench_repro_*.json"
echo "Expected: 100% solved; random-cube mean ~21.7 (w4096) / ~20.4 (w16384)."
echo "Optional deeper reproduction: python harden.py   (seeds, capacity ladder, superflip, ...)"
