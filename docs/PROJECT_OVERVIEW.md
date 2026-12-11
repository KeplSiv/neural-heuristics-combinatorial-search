# Project Overview

## Research question

Can a small neural network learn a useful combinatorial-search heuristic from transition rules alone, and what limits that heuristic when training compute is deliberately small?

The project uses puzzles as controlled laboratories. Every state transition is exact, every proposed solution can be replayed, and some domains can be fully enumerated. This makes it possible to connect learning behavior to search behavior instead of judging the network only by regression loss.

```mermaid
flowchart TD
    Q[Can move rules alone<br/>produce a useful heuristic?]
    Q --> S[Supervised distance regression]
    S -->|Deep generalization failed| V[Deep approximate<br/>value iteration]
    V -->|Full-cube reach| P[Stable value plateau]
    P --> M[Capacity, anchors, symmetry,<br/>noise, and operator tests]
    M --> X[Exact 8-puzzle and<br/>2x2x2 validation]
    X --> C[Joint errors and branching<br/>predict backup behavior]
    X --> R[Universal variance-only<br/>law rejected]
```

## The three phases

### 1. Supervised distance regression

The first system generated scrambled cubes, attached distance-like labels, trained a regressor, and used its outputs in IDA*, weighted A*, or beam search. It worked for shallow states but stopped helping around depth eight. Search could extend that shallow information by several moves, so the complete solver appeared to reach depth 11 to 13.

The failure persisted under exact shallow labels, balanced depth sampling, 48-way symmetry canonicalization, cubie representations, and a fully enumerable 88,179,840-state corner subproblem. Deep training error could become small while held-out predictions collapsed toward a population mean.

This phase established a supervised generalization wall under the tested small-compute setup. It did not prove that global distance regression is impossible in general.

### 2. Deep approximate value iteration

The active system replaces global distance labels with a local Bellman target:

```text
y(s) = 1 + min_a h_target(T(s, a))
```

Solved states are fixed at zero. Targets are produced by a periodically frozen network, so the only domain knowledge used during baseline training is the transition function and the goal test.

This change produced a useful full-cube heuristic. The value estimates were calibrated near the goal but flattened around 11 to 12 on deep cube states. The full solver combined that heuristic with batched beam search and an exact endgame perimeter.

### 3. Mechanism and falsification

The initial explanation was that the minimum over noisy child estimates creates a downward selection bias. A stable value could arise when the one-step cost is balanced by the child mean-to-min gap.

Later measurements showed that sibling variation combines two sources:

- real variation in optimal child distances;
- prediction error relative to each child's true distance.

The final exact-domain study retained both quantities. It fully enumerated the 8-puzzle and a fixed-corner 2x2x2 quotient, injected controlled independent noise, varied effective branching factor while holding parent distributions fixed, and compared five backup operators.

Calibration-derived predictions covered all ten primary held-out means. However, the 8-puzzle violated the preregistered strict monotonicity criterion at the final noise step. The universal variance-only theory was rejected.

## Current conclusion

Bellman minimum selection is a real mechanism, but there is no context-free mapping from noise variance to a unique plateau height. The full joint distribution of child distances and model errors matters, as do error dependence, branching factor, backup operator, projection, and optimization dynamics.

```mermaid
flowchart LR
    A[True child-distance<br/>variation] --> E[Observed backup<br/>equilibrium]
    B[Prediction-error<br/>distribution] --> E
    C[Effective<br/>branching factor] --> E
    D[Backup operator<br/>and projection] --> E
```

## What is novel here

The individual ingredients are standard: value iteration, neural approximation, beam search, exact breadth-first search, ensembles, and soft backups. The contribution is the combined minimal-compute experimental program:

- a small solver that exposes rather than hides failure modes;
- systematic negative results across representation, capacity, targets, and search;
- exact separation of action-value variation from prediction error;
- preregistered out-of-sample predictions and explicit falsification criteria;
- honest correction of claims that did not survive stronger evaluation.
