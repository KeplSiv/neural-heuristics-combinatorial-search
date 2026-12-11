# Architecture and Design

## System flow

```mermaid
flowchart LR
    subgraph Training
        A[Fresh sampled states] --> B[Expand 18 children]
        B --> C[Frozen target network]
        C --> D[One plus minimum<br/>child value]
        D --> E[Four Adam updates]
        E -->|Copy every 25 iterations| C
    end

    subgraph Solving
        F[Uniform random cube] --> G[Expand beam frontier]
        H[Trained heuristic] --> I[Batch-score children]
        G --> I
        I --> J[Deduplicate and keep<br/>lowest-value states]
        J --> G
        J --> K[Depth-six exact perimeter]
        K --> L[Exact walk-down]
        L --> M[Replay verification]
    end

    E --> H
```

The value network and the search algorithm have different responsibilities. The network ranks promising states. Search supplies breadth and recovers from imperfect ranking. The exact endgame provides guaranteed completion once a frontier state enters the stored perimeter.

## Cube engine

`davi/cube_np.py` represents a cube as 54 integer facelets in standard URFDLB order. The 18 HTM actions are cached as permutations derived from the RubikTwoPhase cubie implementation.

Important design choices:

- move application is a NumPy gather;
- a batch has shape `(batch, 54)`;
- one-hot network input has shape `(batch, 324)`;
- the solved state is tested exactly;
- all returned move sequences are replayed before being counted as solved.

The bundled `perms.npz` makes ordinary transition use independent of RubikTwoPhase. RubikTwoPhase is still required by the full self-test and uniform-state generator.

## Neural heuristic

The baseline MLP is:

```text
324 -> 1024 -> 512 -> 1
```

It has 858,113 parameters, uses ReLU hidden layers, float32 arithmetic, a hand-written Adam optimizer, and global gradient clipping.

Each baseline iteration:

1. samples 5,000 fresh scramble-walk states;
2. expands all 18 children;
3. scores children with the frozen target network;
4. forms `1 + min(child value)` targets;
5. clamps solved children and solved parents to zero;
6. performs four minibatch updates;
7. refreshes the target network every 25 iterations.

The curriculum increases maximum scramble length from 8 to 30. Scramble length is a sampling control, not an exact distance label.

```mermaid
sequenceDiagram
    participant S as Sampled state
    participant T as Target network
    participant O as Online network
    S->>T: Score all 18 children
    T-->>S: Minimum child value
    S->>O: Train toward 1 + minimum
    Note over T,O: Solved states are clamped to zero
    O-->>T: Copy parameters every 25 iterations
```

## Search

`davi/neural_solve.py` performs level-synchronous beam search. For each layer it expands all actions for the entire frontier, evaluates them in one batch, deduplicates by compact hashes, and keeps the lowest predicted values.

`davi/bidir_solve.py` adds an exact BFS perimeter around the goal. The depth-six table contains 8,240,087 states. When the beam reaches a perimeter state, the solver follows exact stored depths to the goal.

The hash is a compact search optimization, not a proof of state identity. A rare collision could discard a state, but cannot create a false solution because final sequences are replayed through the full facelet engine.

## Exact-domain validation

`davi/validate_noise_equilibrium.py` contains independent enumerators for:

- all 181,440 reachable 8-puzzle states;
- all 3,674,160 states in the fixed-DBL-corner 2x2x2 U/R/F quotient.

Two small regressors are trained on disjoint samples. Calibration and held-out parent sets are distance-stratified and disjoint. For every retained child, the analysis records true child-distance variation and prediction error separately.

Projected Bellman dynamics operate over exact-distance shells. This makes the experiment enumerable and controlled, but it is not identical to retraining a state-level neural value function after every intervention.

## Why NumPy

The implementation deliberately avoids a large training framework. This keeps the compute path visible, makes the parameter and memory budgets easy to audit, and supports the project's minimal-compute focus. It is not presented as the fastest possible implementation.
