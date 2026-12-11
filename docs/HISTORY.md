# Development History

## Stage 1: Supervised solver

The project began with TensorFlow models trained on scramble-derived or exact shallow labels. Search used variants of IDA*, weighted A*, and beam search. The system reached moderate scrambles but did not generalize deeply.

Two early engineering problems complicated this phase. The legacy facelet ordering did not match standard row-major Kociemba conventions, and legacy documentation listed incorrect opposite-color pairs. Direct solver interoperation therefore failed until a clean standard URFDLB engine replaced the old representation.

## Stage 2: NumPy transition engine

The active engine derived every move permutation from RubikTwoPhase rather than hand-coding sticker geometry. This decision followed a symmetry bug in a hand-coded rotation: a sign error on the F/B mapping survived a common `R U R' U'` test because that sequence did not exercise the faulty faces.

The final engine checks all generators and standard cube identities.

## Stage 3: DAVI baseline

The first successful value-iteration run trained for 6,676 iterations, about 35 minutes on the original laptop-class CPU. It produced a full-cube search heuristic and revealed the deep value plateau.

Later saturation curves showed that most useful learning completed near 1,000 iterations. The long first run was still valuable because it established that the plateau was stable rather than an early-training snapshot.

## Stage 4: Mechanism tests

The project tested symmetry, distributional outputs, double estimation, target averaging, capacity, training length, exact anchors, path-label training, and local solution polishing.

Several attractive explanations failed:

- representation was not the primary bottleneck;
- additional parameters did not lift the plateau under matched iterations;
- exact anchors accelerated training but did not lift the ceiling;
- path-label training destabilized the value function;
- double estimation did not survive seeded replication as a decisive improvement.

## Stage 5: Solver hardening

The solver gained a depth-six exact endgame, solution replay verification, uniform random-state benchmarks, HTM and QTM reporting, seeded ablations, a beam-width ladder, and a superflip audit.

During this stage, a supposed 25-second Kociemba audit was discovered to be invalid because the Python API did not accept the assumed timeout argument. The code had caught the resulting exception. The surviving numbers were reframed as default single-shot Kociemba comparisons.

## Stage 6: Transfer and exact domains

The 15-puzzle established that the training recipe transfers beyond the cube, although it did not isolate which structural domain property caused the different value behavior.

The 8-puzzle and 2x2x2 study then supplied exact distances for every state. It introduced sealed predictions, held-out evaluation, controlled noise, fixed parent distributions, branching interventions, and predefined rejection criteria.

The result was scientifically mixed in the useful sense: out-of-sample predictions succeeded, but the strongest universal monotonic claim failed on the 8-puzzle.

## Stage 7: Clean research artifact

This repository separates active code, raw lightweight results, and documentation from the original workspace's virtual environments, checkpoints, render intermediates, and obsolete supervised pipeline. The historical failures are documented because they explain why the current architecture exists.
