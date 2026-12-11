# Repository Map

```mermaid
flowchart TD
    R[Repository root]
    R --> D[davi/<br/>code and experiments]
    R --> O[docs/<br/>methods and interpretation]
    R --> T[tests/<br/>fast integrity checks]
    D --> C[Core training<br/>and search]
    D --> E[Exact-domain<br/>validation]
    D --> J[Raw JSON<br/>results]
```

## Core implementation

| File | Purpose |
|---|---|
| `davi/cube_np.py` | Vectorized URFDLB facelet engine and move self-tests |
| `davi/mlp.py` | NumPy MLP, Adam optimizer, scalar and distributional losses |
| `davi/davi_train.py` | Baseline deep approximate value iteration |
| `davi/neural_solve.py` | Batched beam search and solution verification |
| `davi/bidir_solve.py` | Exact BFS perimeter, lookup, and exact walk-down |
| `davi/solve.py` | Small solver-facing command-line wrapper |

## Training variants and ablations

| File | Purpose |
|---|---|
| `davi/davi2_train.py` | Double-estimator and target-symmetry variants |
| `davi/davi3_train.py` | Distributional-head experiment |
| `davi/davi4_relay.py` | Exact tablebase anchoring |
| `davi/davi5_curve.py` | Training-state saturation curve |
| `davi/exit_train.py` | Reproduction of path-label value collapse |
| `davi/symtta.py` | 48 cube symmetries and test-time averaging |
| `davi/polish.py` | Exact sliding-window solution shortener |

## Evaluation

| File | Purpose |
|---|---|
| `davi/benchmark.py` | Paired depth-controlled benchmark harness |
| `davi/bench1000.py` | Uniform 1,000-state cube benchmark |
| `davi/harden.py` | Seeds, capacity, anchors, superflip, QTM, 15-puzzle checks |
| `davi/audit_optimality.py` | Kociemba reference audit |
| `davi/puzzle15.py` | 15-puzzle environment, training, and solving |

## Exact-domain study

| File | Purpose |
|---|---|
| `davi/validate_noise_equilibrium.py` | Enumeration, preregistration, sealed predictions, held-out evaluation |
| `davi/build_noise_equilibrium_report.py` | Optional formatted report generator |
| `davi/noise_equilibrium_results/preregistration.json` | Frozen study design and falsification rules |
| `davi/noise_equilibrium_results/predictions_before_heldout.json` | Sealed calibration-derived predictions |
| `davi/noise_equilibrium_results/results.json` | Held-out measurements and verdicts |

## Saved results

`davi/runs/` contains lightweight benchmark tables. `davi/runs_harden/results.json` contains the publication-hardening summaries. These are source data for the values documented in `docs/RESULTS.md`.
