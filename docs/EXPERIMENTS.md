# Experimental Program

```mermaid
flowchart TB
    S1[Study 1<br/>Supervised wall] -->|Motivated local targets| S2[Study 2<br/>Baseline value iteration]
    S2 --> S3[Study 3<br/>Plateau interventions]
    S2 --> S4[Study 4<br/>Search scaling]
    S2 --> S5[Study 5<br/>15-puzzle transfer]
    S3 --> S6[Study 6<br/>Exact-domain validation]
    S4 --> O1[Width improves quality<br/>with diminishing returns]
    S5 --> O2[Recipe transfers,<br/>optimality gap unpaired]
    S6 --> O3[Predictions covered<br/>held-out outcomes]
    S6 --> O4[Universal monotonic<br/>theory rejected]
```

## Study 1: Supervised wall

The original hypothesis was that better labels, representations, or symmetry handling would allow direct distance regression to generalize deeply.

Interventions included:

1. scramble-length labels checked against exact shallow distances;
2. exact BFS labels through depth eight;
3. balanced labels from depth one through twenty;
4. 48-way spatial symmetry canonicalization;
5. cubie-coordinate inputs;
6. exact labels from a fully enumerable corner subproblem.

The deep failure persisted. Training loss could be low while held-out outputs collapsed toward a mean. This motivated local Bellman training.

## Study 2: Baseline value iteration

The baseline DAVI model was trained with no optimal-distance labels. Calibration curves measured the learned value as scramble depth increased. Beam-search benchmarks then tested whether the values were useful even after absolute calibration flattened.

The initial long run used 6,676 iterations and took about 35 minutes on the original consumer CPU. Later controlled curves showed that the main plateau was already present near 1,000 iterations.

## Study 3: Plateau interventions

The following interventions tested different explanations:

| Intervention | Purpose | Outcome |
|---|---|---|
| More iterations and states | Test data or optimization shortage | Hard saturation |
| Width 256 to 2,048 | Test capacity | No monotonic ceiling gain |
| Distributional head | Test scalar-output bottleneck | Null or slightly worse overall |
| Inference symmetry averaging | Reduce prediction variance | Negligible gain at high cost |
| Double estimator | Reduce minimum-selection bias | `+0.30 +/- 0.54`, inconclusive |
| Target symmetry averaging | Reduce target variance | `+0.45 +/- 0.34`, weak signal |
| Exact depth-six anchors | Propagate trusted values | About 10x faster, same ceiling |
| Fuzzy zero anchors | Add approximate solved region | Value collapse |
| Path-derived upper bounds | Add search supervision | Value collapse |
| Local exact polishing | Remove obvious sequence defects | One move gained in 1 of 6 cases |

## Study 4: Search scaling

Beam width was varied while keeping the model fixed. Search quality improved reliably, but every fourfold width increase bought fewer moves than the previous increase. This established a measured compute-quality tradeoff instead of treating search as a fixed wrapper.

Depth-five and depth-six exact perimeters measured the benefit of exact endgames. They improved speed and produced modest length reductions, but did not explain most excess solution length.

## Study 5: Transfer to the 15-puzzle

The environment was changed while retaining the value-iteration recipe. The solver completed 15 of 15 sampled uniformly random final positions with a mean length of 54.73. Because the exact optimal distances of those specific instances were not computed, the experiment supports feasibility and transfer, not a paired optimality-gap claim.

## Study 6: Exact-domain validation

The preregistration fixed:

- noise levels `0, 0.25, 0.5, 1, 2`;
- five seeds per noise level;
- effective branching factors `2, 3, 4` for the 8-puzzle;
- effective branching factors `2, 3, 4, 6, 9` for the 2x2x2 quotient;
- hard-min, cross-fitted, ensemble, bias-corrected, and soft-min operators;
- matched allocation of two prediction passes;
- a strict monotonicity test and sealed 95 percent prediction intervals.

Predictions were written and hashed before held-out evaluation. The 8-puzzle rejected the universal monotonic theory. The 2x2x2 domain did not reject it. All ten primary held-out means fell within the sealed prediction intervals.

```mermaid
flowchart LR
    A[Enumerate exact domains] --> B[Disjoint train,<br/>calibration, held-out splits]
    B --> C[Measure joint<br/>child errors]
    C --> D[Write and hash<br/>predictions]
    D --> E[Open held-out phase]
    E --> F{Preregistered tests}
    F -->|8-puzzle| G[Rejected]
    F -->|2x2x2| H[Not rejected]
    F --> I[10 of 10 primary<br/>intervals covered]
```

## Experimental hygiene

The project treats failed hypotheses as results. Raw JSON outputs are preserved, metrics are labeled HTM or QTM, proposed solutions are replay-verified, and corrected comparisons remain documented in `LIMITATIONS.md`.
