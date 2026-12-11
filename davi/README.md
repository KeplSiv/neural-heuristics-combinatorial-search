# DAVI Research Code

This directory contains the active NumPy implementation for training, solving, ablations, and exact-domain validation.

## Minimal workflow

From this directory, after installing the repository requirements:

```bash
python cube_np.py
python davi_train.py 1200
python -c "import bidir_solve; bidir_solve.build_perimeter(6)"
python benchmark.py perim --perim=6 --width=4096
```

The baseline checkpoint is written to `runs/ckpt_latest.npz`. Large checkpoints and perimeters are intentionally ignored by Git.

## Publication workflow

`reproduce.sh` trains the baseline and staged target variant, builds the exact endgame, and runs representative benchmarks. `harden.py` contains the seeded publication checks. `bench1000.py` runs the uniform random-cube protocol but expects the staged checkpoint at `runs2_dt4/ckpt_latest.npz`.

## Exact-domain workflow

```bash
python validate_noise_equilibrium.py
```

The script fully enumerates both domains and can require substantial memory and time. Do not use `--force` unless intentionally changing the preregistered design.

## Important metric conventions

- Cube action space: 18 moves in the half-turn metric.
- HTM counts a face turn of 90 or 180 degrees as one move.
- QTM counts a 180-degree turn as two moves.
- Scramble length is not assumed to equal optimal distance.
- A solve is counted only after replay reaches the exact solved state.

See the repository-level documentation for rationale, results, limitations, and artifact policy.
