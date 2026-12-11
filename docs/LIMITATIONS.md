# Limitations and Corrected Claims

This file is part of the research record. It distinguishes current evidence from claims that were weakened, rejected, or corrected.

## Solver quality

The solver achieved complete sampled reach, but it is not state of the art in efficiency or solution quality.

- At width 16,384 it averages 27.62 QTM, which is worse than the approximately 21.5 QTM reported for DeepCubeA and approximately 21.26 QTM reported for EfficientCube.
- The default Kociemba implementation solves the same benchmark states in milliseconds, while the neural solver takes seconds.
- The contribution is minimal training compute and mechanistic measurement, not superiority over classical cube solvers.

## Metric correction

An early comparison placed this project's 20.68 HTM beside DeepCubeA's approximately 21.5 QTM and described the former as shorter. That comparison mixed metrics and was removed. HTM and QTM must always be reported separately.

## Noise-equilibrium correction

An early account treated sibling prediction spread as prediction noise. Siblings also have genuinely different optimal distances. The exact-domain study therefore separates true child-distance variation from error `h - d*`.

The strongest theory predicted a monotonic relationship between controlled noise and plateau height. The 8-puzzle violated the preregistered criterion, so a universal variance-only law is rejected.

The narrower mechanism remains supported: min-based backups select from a joint distribution of action values and errors, and calibration measurements predicted held-out primary outcomes.

## Intervention uncertainty

- The double-estimator gain was `+0.30 +/- 0.54` over three seeds and is not distinguishable from zero.
- Target symmetry averaging showed `+0.45 +/- 0.34`, which is weak evidence.
- Capacity comparisons used a matched iteration budget that may undertrain the largest model.
- The local exact polishing study contained only six solutions.

## Exact-domain projection

The controlled validation uses distance-shell projected Bellman dynamics with damping, clamping, and an iteration cap. Projection can introduce cycles or multiple basins. It is not direct evidence that fresh state-level neural fitted value iteration would produce identical equilibria.

## 15-puzzle comparison

The tested 15-puzzle instances were not paired with exact optimal distances. Comparing their mean solution length to a literature population mean does not establish a mean per-instance optimality gap.

## Labels and anchors

- Scramble length is not exact distance because paths can cancel.
- Fuzzy low-value states used as zero anchors caused value collapse.
- Search-path labels were upper bounds with substantial positive bias and changed both target mean and variance. Their collapse experiment does not isolate variance causally.
- Exact depth-six values accelerated training but did not add six moves to the plateau radius. The earlier additive-anchor prediction was rejected.

## Implementation limits

- Compact search hashes can collide and silently discard a candidate, although final replay prevents a false solution.
- Training checkpoints save parameters but not Adam moments.
- The publication checkpoint and depth-six perimeter are too large for ordinary Git and are not included here.
- Some original development files were cloud-offloaded. This cleaned repository uses the intact local research bundle as its canonical code source.
