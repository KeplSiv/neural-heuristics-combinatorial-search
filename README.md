# Neural Heuristics for Combinatorial Search

[![Tests](https://github.com/KeplSiv/neural-heuristics-combinatorial-search/actions/workflows/tests.yml/badge.svg)](https://github.com/KeplSiv/neural-heuristics-combinatorial-search/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Minimal-compute experiments on learned search heuristics for the 3x3x3 Rubik's Cube, 15-puzzle, 8-puzzle, and a fully enumerable 2x2x2 cube quotient.

The project began with a practical question: can a small neural network learn a useful cost-to-go heuristic from legal moves alone, without optimal-solution labels? It grew into a study of why Bellman-trained heuristics develop value plateaus, which interventions change those plateaus, and how search compensates for imperfect learned values.

The active implementation is written in NumPy and runs on CPU. The repository also contains the preregistered exact-domain validation, lightweight raw result files, and the documentation needed to understand and reproduce the work.

```mermaid
flowchart LR
    A[Puzzle move rules] --> B[Deep approximate<br/>value iteration]
    B --> C[858K-parameter<br/>NumPy heuristic]
    C --> D[Batched<br/>beam search]
    E[8.2M-state exact<br/>endgame table] --> D
    D --> F[Replay-verified<br/>solution]
```

## Headline result

The complete solver combines three components:

1. an 858,113-parameter value network trained from cube transitions;
2. batched beam search over all 18 half-turn-metric actions;
3. an exact breadth-first endgame table containing 8,240,087 states through depth six.

On 1,000 uniformly random legal cube states, the width-16,384 configuration solved 1,000/1,000 instances with a mean solution length of 20.675 HTM and a median runtime of 10.89 seconds on the benchmark machine. Every reported solution was replayed through the independent move engine before being accepted.

| Beam width | Cases | Solved | Mean HTM | Mean QTM | Median time |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 150 | 150 | 23.79 | 32.23 | 0.95 s |
| 4,096 | 1,000 | 1,000 | 21.92 | 29.41 | 3.15 s |
| 16,384 | 1,000 | 1,000 | 20.68 | 27.62 | 10.89 s |
| 65,536 | 100 | 100 | 19.92 | 26.63 | 39.07 s |

These results demonstrate reach under a small training budget, not state-of-the-art optimality. The width-16,384 solver is slower than the classical Kociemba implementation and produces longer QTM solutions than DeepCubeA and EfficientCube.

## Why this project exists

Supervised distance regression learned shallow cube distances but generalized poorly at depth, even with exact labels, symmetry reduction, alternative representations, and a fully enumerable corner subproblem. Deep approximate value iteration produced a useful heuristic, but its values flattened around 11 to 12.

The project then tested possible explanations rather than treating the first plausible story as settled. Capacity, additional iterations, distributional outputs, symmetry averaging, double estimation, exact anchors, controlled noise, branching factor, and alternative backup operators were all measured. The exact-domain study ultimately rejected the strongest universal noise-monotonicity claim on the 8-puzzle while retaining a narrower conclusion: measured joint child errors and branching structure predict min-backup behavior out of sample.

## Repository map

```text
.
├── davi/                         Active NumPy implementation and experiments
│   ├── cube_np.py                Vectorized 3x3x3 transition engine
│   ├── mlp.py                    MLP, Adam, scalar and distributional heads
│   ├── davi_train.py             Baseline deep approximate value iteration
│   ├── neural_solve.py           Batched neural beam search
│   ├── bidir_solve.py            Exact BFS perimeter and walk-down
│   ├── harden.py                 Seeded ablations and publication checks
│   ├── puzzle15.py               15-puzzle transfer experiment
│   ├── validate_noise_equilibrium.py
│   │                              Exact 8-puzzle and 2x2x2 study
│   ├── runs/                     Lightweight benchmark JSON files
│   └── noise_equilibrium_results/
│                                  Preregistration, sealed predictions, results
├── docs/                         Design, methods, results, limits, history
├── tests/                        Fast local integrity tests
├── requirements.txt
└── LICENSE
```

See [Repository Map](docs/REPOSITORY_MAP.md) for a file-by-file guide.

## Quick start

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Run the cube-engine self-test:

```bash
cd davi
python cube_np.py
```

Train the baseline value network:

```bash
python davi_train.py 1200
```

Build the exact depth-six endgame table:

```bash
python -c "import bidir_solve; bidir_solve.build_perimeter(6)"
```

Benchmark the trained model:

```bash
python benchmark.py perim --perim=6 --width=4096
```

The end-to-end reproduction script is `davi/reproduce.sh`. It trains new checkpoints and can take hours because the search benchmarks dominate runtime.

## Exact-domain validation

The validation script fully enumerates 181,440 reachable 8-puzzle states and the 3,674,160-state fixed-corner 2x2x2 U/R/F quotient. It then trains two small regressors, seals calibration-derived predictions, and only afterward evaluates held-out parent states.

```bash
cd davi
python validate_noise_equilibrium.py
```

This experiment is deliberately expensive and creates cache files under `davi/noise_equilibrium_results/cache/`. The original preregistration, sealed prediction artifact, and final results are already included.

## Documentation

- [Project overview](docs/PROJECT_OVERVIEW.md)
- [Architecture and design](docs/ARCHITECTURE.md)
- [Experimental program](docs/EXPERIMENTS.md)
- [Results and interpretation](docs/RESULTS.md)
- [Reproducibility guide](docs/REPRODUCIBILITY.md)
- [Limitations and corrected claims](docs/LIMITATIONS.md)
- [Development history](docs/HISTORY.md)
- [Artifact and data policy](docs/ARTIFACTS.md)

## Citation

Software citation metadata is provided in `CITATION.cff`.

## License

Released under the MIT License. See `LICENSE`.
