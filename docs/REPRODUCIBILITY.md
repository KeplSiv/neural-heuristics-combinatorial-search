# Reproducibility Guide

## Environment

Recommended setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The core training and search code depends on NumPy. RubikTwoPhase supplies a trusted cubie implementation for move derivation and uniform legal-state generation. Kociemba is used only for reference lengths and audits, never to guide the neural solver.

## Fast checks

From the repository root:

```bash
python -m unittest discover -s tests -v
cd davi
python cube_np.py
```

Expected cube-engine output:

```text
cube_np self-test: PASS
```

## Baseline training

```bash
cd davi
python davi_train.py 1200
```

The script writes `runs/ckpt_latest.npz` and resumes automatically when that file exists. Optimizer moments are not stored, so resumed optimization is operationally useful but not bitwise equivalent to an uninterrupted run.

## Endgame construction

```bash
python -c "import bidir_solve; bidir_solve.build_perimeter(6)"
```

This writes a large NPZ table under `davi/runs/`. It is intentionally excluded from version control.

## Solver evaluation

After training and perimeter construction:

```bash
python benchmark.py perim --perim=6 --width=4096 --ckpt=runs/ckpt_latest.npz --tag=local
```

The publication benchmark script expects the polished checkpoint at `runs2_dt4/ckpt_latest.npz`:

```bash
python bench1000.py --width=4096 --n=1000 --tag=local_w4096
```

If that checkpoint does not exist, first run the staged training commands in `reproduce.sh` or change the checkpoint path in a local experimental branch.

## One-command reproduction

```bash
cd davi
./reproduce.sh
```

This creates a local virtual environment if necessary, trains fresh models, builds the perimeter, and runs representative benchmarks. Runtime varies substantially by CPU and is dominated by search.

## Exact-domain experiment

```bash
cd davi
python validate_noise_equilibrium.py
```

The script:

1. verifies or writes the preregistration;
2. enumerates both exact domains;
3. creates disjoint training, calibration, and held-out sets;
4. trains two regressors per domain;
5. writes calibration-derived predictions;
6. hashes and seals that artifact;
7. runs held-out analysis;
8. writes final verdicts.

Do not pass `--force` unless intentionally declaring a different study. Enumeration and model caches are written under `noise_equilibrium_results/cache/` and are ignored by Git.

## Regenerating the formatted validation report

```bash
cd davi
python build_noise_equilibrium_report.py
```

This optional step requires Pillow and python-docx.

## Seed and timing notes

- benchmark uniform-state generation seeds both NumPy and Python's global RNG because RubikTwoPhase versions may use the latter;
- training scripts are not universally deterministic unless every RNG path is fixed;
- wall times depend on CPU contention, BLAS implementation, memory bandwidth, and beam width;
- compare result quality independently from runtime when machines differ.
