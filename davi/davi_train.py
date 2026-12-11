"""
DAVI (Deep Approximate Value Iteration) heuristic training — entirely neural.

Target for each state s:  y(s) = 1 + min over 18 children of h_target(child),
with h(solved) = 0.  Targets come from the network's own (periodically frozen)
copy, anchored at the goal — the only external knowledge is the cube's move
rules.  No solver, no pattern database, no distance labels anywhere.

This is the local learning signal that generalized more effectively than the
supervised absolute-distance baselines in the experiments documented here.

Usage:  davi_train.py [max_iters]     (resumes from runs/ckpt_latest.npz)
Stop early: create runs/STOP.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import mlp

RUNS = os.path.join(HERE, "runs")
os.makedirs(RUNS, exist_ok=True)
CKPT = os.path.join(RUNS, "ckpt_latest.npz")

B          = 5000                 # states per iteration (fresh every iter)
KMAX       = 30                   # max scramble depth (curriculum-ramped)
COPY_EVERY = 25                   # target-network refresh period (iters)
CKPT_EVERY = 25
SIZES      = [324, 1024, 512, 1]


def lr_at(i):
    return 1e-3 if i < 800 else (5e-4 if i < 3000 else 2e-4)


def k_at(i):
    return min(KMAX, 8 + i // 75)   # reaches KMAX by iter ~1650


def save(params, it, path=CKPT):
    d = dict(params)
    d["_iter"] = np.array(it)
    tmp = os.path.join(RUNS, "ckpt_tmp.npz")
    np.savez(tmp, **d)
    os.replace(tmp, path)


def h_probe(params, rng):
    """Mean prediction by scramble depth — watch values propagate outward."""
    outs = []
    for k in (1, 3, 5, 8, 12, 16, 20, 25, 30):
        S, _ = cube.scramble_batch(300, k, rng, fixed=True)
        outs.append(f"{k}:{mlp.forward(params, cube.encode(S)).mean():.1f}")
    return " ".join(outs)


def main():
    max_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 1800
    rng = np.random.default_rng()

    if os.path.exists(CKPT):
        d = np.load(CKPT)
        params = {k: d[k].copy() for k in d.files if k != "_iter"}
        start = int(d["_iter"]) + 1
        print(f"resumed from iter {start - 1}", flush=True)
    else:
        params = mlp.init(SIZES, seed=1)
        start = 0
    target = {k: v.copy() for k, v in params.items()}
    opt = mlp.adam_init(params)

    for i in range(start, max_iters):
        t0 = time.time()
        K = k_at(i)
        S, _ = cube.scramble_batch(B, K, rng)

        # Bellman-style targets from the frozen target net
        CH = np.concatenate([S[:, cube.PERMS[m]] for m in range(18)])
        hc = mlp.forward(target, cube.encode(CH))
        np.maximum(hc, 0.0, out=hc)
        hc[(CH == cube.SOLVED).all(axis=1)] = 0.0
        y = (1.0 + hc.reshape(18, B).min(axis=0)).astype(np.float32)
        y[(S == cube.SOLVED).all(axis=1)] = 0.0

        # 4 Adam steps on the fresh batch
        X = cube.encode(S)
        order = rng.permutation(B)
        lr = lr_at(i)
        losses = []
        for q in range(4):
            idx = order[q * B // 4:(q + 1) * B // 4]
            loss, g = mlp.loss_and_grads(params, X[idx], y[idx])
            mlp.adam_step(params, g, opt, lr)
            losses.append(loss)

        if not np.isfinite(np.mean(losses)):
            print("NaN loss — aborting.", flush=True)
            save(params, i)
            return

        if (i + 1) % COPY_EVERY == 0:
            target = {k: v.copy() for k, v in params.items()}

        line = (f"iter {i:>5}  K {K:>2}  lr {lr:.0e}  loss {np.mean(losses):8.4f}  "
                f"ymean {y.mean():5.2f}  {time.time() - t0:4.1f}s")
        if (i + 1) % COPY_EVERY == 0:
            line += "   h| " + h_probe(params, rng)
        print(line, flush=True)

        if i % CKPT_EVERY == 0 and i > 0:
            save(params, i)
        if os.path.exists(os.path.join(RUNS, "STOP")):
            print("STOP file found — saving and exiting.", flush=True)
            save(params, i)
            return

    save(params, max_iters - 1)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
