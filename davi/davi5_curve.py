"""
r(compute) — calibration radius & value-magnitude ceiling vs training compute.

One clean trajectory: plain DAVI (fixed K=30 uniform scramble depths, constant
lr, no curriculum, no double/TTA — a single controlled variable: iterations),
snapshotted at a 2x ladder.  At each snapshot we probe mean h by scramble
depth and record:

  radius r(t)  = largest k <= 14 with mean_h(k) >= k - 1.0
                 (for k<=14 random-walk depth ~ true distance, so k is the
                  truth proxy; beyond that walks saturate)
  ceiling C(t) = mean h at k=30 (the value-magnitude plateau)

Output: runs5_curve/curve.json + printed table.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import mlp

RUNS = os.path.join(HERE, "runs5_curve")
os.makedirs(RUNS, exist_ok=True)

B        = 5000
KMAX     = 30
LR       = 5e-4
COPY     = 25
LADDER   = [125, 250, 500, 1000, 2000, 4000]
PROBE_KS = list(range(1, 15)) + [16, 20, 25, 30]


def probe(params, rng):
    out = {}
    for k in PROBE_KS:
        S, _ = cube.scramble_batch(400, k, rng, fixed=True)
        out[k] = float(mlp.forward(params, cube.encode(S)).mean())
    return out


def radius(pr):
    r = 0
    for k in range(1, 15):
        if pr[k] >= k - 1.0:
            r = k
        else:
            break
    return r


def main():
    rng = np.random.default_rng(9)
    params = mlp.init([324, 1024, 512, 1], seed=9)
    target = {k: v.copy() for k, v in params.items()}
    opt = mlp.adam_init(params)
    results = []
    t0 = time.time()

    for i in range(max(LADDER)):
        S, _ = cube.scramble_batch(B, KMAX, rng)
        CH = np.concatenate([S[:, cube.PERMS[m]] for m in range(18)])
        hc = np.maximum(mlp.forward(target, cube.encode(CH)), 0.0)
        hc[(CH == cube.SOLVED).all(axis=1)] = 0.0
        y = (1.0 + hc.reshape(18, B).min(axis=0)).astype(np.float32)
        y[(S == cube.SOLVED).all(axis=1)] = 0.0
        X = cube.encode(S)
        order = rng.permutation(B)
        for q in range(4):
            idx = order[q * B // 4:(q + 1) * B // 4]
            loss, g = mlp.loss_and_grads(params, X[idx], y[idx])
            mlp.adam_step(params, g, opt, LR)
        if not np.isfinite(loss):
            print("NaN — abort", flush=True)
            return
        if (i + 1) % COPY == 0:
            target = {k: v.copy() for k, v in params.items()}
        if (i + 1) in LADDER:
            pr = probe(params, rng)
            row = {"iters": i + 1, "states_seen": (i + 1) * B,
                   "radius": radius(pr), "ceiling": pr[30],
                   "probe": {str(k): round(v, 2) for k, v in pr.items()},
                   "wall_s": round(time.time() - t0, 1)}
            results.append(row)
            print(f"iters {i+1:>5}  states {row['states_seen']:>10,}  "
                  f"radius {row['radius']:>2}  ceiling {row['ceiling']:5.2f}  "
                  f"({row['wall_s']:.0f}s)", flush=True)
            with open(os.path.join(RUNS, "curve.json"), "w") as f:
                json.dump(results, f, indent=1)

    print("\nfinal table:", flush=True)
    print(f"{'iters':>6} {'states':>12} {'radius':>7} {'ceiling':>8}")
    for r in results:
        print(f"{r['iters']:>6} {r['states_seen']:>12,} {r['radius']:>7} "
              f"{r['ceiling']:>8.2f}")


if __name__ == "__main__":
    main()
