"""
DAVI v3 — DISTRIBUTIONAL head at v2's exact iteration budget.

Architecture change only: the scalar MSE head becomes a 25-bin classification
head (softmax over distances 0..24, cross-entropy vs soft two-hot targets,
h = expectation).  Motivation: MSE on nearly-flat deep targets produces the
value blur we measured (h 12.2/12.3/12.4 for true ~15/17/18); cross-entropy
must place mass in the right *bin*, preserving discrimination between
adjacent depths (C51 lineage; Farebrother et al. 2024).

Training schedule replicates v2 EXACTLY so any difference is attributable to
the head alone: iters 0-6675 plain min targets (davi_train recipe, curriculum
K 8->30, lr 1e-3/5e-4/2e-4), 6676-7675 + double-estimator, 7676-8675
+ symmetry-averaged target evals (tta=4).

Usage: davi3_train.py [max_iters=8676]     (resumes from runs3_dist ckpt)
Stop early: create runs3_dist/STOP.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import mlp

RUNS = os.path.join(HERE, "runs3_dist")
os.makedirs(RUNS, exist_ok=True)
CKPT = os.path.join(RUNS, "ckpt_latest.npz")

B          = 5000
KMAX       = 30
NBINS      = 25
COPY_EVERY = 25
CKPT_EVERY = 25
SIZES      = [324, 1024, 512, NBINS]
DOUBLE_AT  = 6676     # v2 schedule: double-estimator from here
TTA_AT     = 7676     # v2 schedule: + tta=4 target evals from here


def lr_at(i):
    return 1e-3 if i < 800 else (5e-4 if i < 3000 else 2e-4)


def k_at(i):
    return min(KMAX, 8 + i // 75)


def save(params, it):
    d = dict(params)
    d["_iter"] = np.array(it)
    tmp = os.path.join(RUNS, "ckpt_tmp.npz")
    np.savez(tmp, **d)
    os.replace(tmp, CKPT)


def h_probe(params, rng):
    outs = []
    for k in (1, 5, 8, 12, 16, 20, 25, 30):
        S, _ = cube.scramble_batch(300, k, rng, fixed=True)
        outs.append(f"{k}:{mlp.forward(params, cube.encode(S)).mean():.1f}")
    return " ".join(outs)


def main():
    max_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 8676
    rng = np.random.default_rng()

    if os.path.exists(CKPT):
        d = np.load(CKPT)
        params = {k: d[k].copy() for k in d.files if k != "_iter"}
        start = int(d["_iter"]) + 1
        print(f"resumed from iter {start - 1}", flush=True)
    else:
        params = mlp.init(SIZES, seed=2)
        start = 0
    target = {k: v.copy() for k, v in params.items()}
    opt = mlp.adam_init(params)

    syms = None

    for i in range(start, max_iters):
        t0 = time.time()
        use_double = i >= DOUBLE_AT
        tta_m = 4 if i >= TTA_AT else 0
        if tta_m and syms is None:
            import symtta
            syms = symtta.load_syms()

        K = k_at(i)
        S, _ = cube.scramble_batch(B, K, rng)
        CH = np.concatenate([S[:, cube.PERMS[m]] for m in range(18)])
        solved_child = (CH == cube.SOLVED).all(axis=1)

        if tta_m:
            import symtta
            h_tg = symtta.h_tta(target, CH, syms, m=tta_m)
        else:
            h_tg = mlp.forward(target, cube.encode(CH))
        np.maximum(h_tg, 0.0, out=h_tg)
        h_tg[solved_child] = 0.0
        h_tg = h_tg.reshape(18, B)

        if use_double:
            h_on = mlp.forward(params, cube.encode(CH))
            np.maximum(h_on, 0.0, out=h_on)
            h_on[solved_child] = 0.0
            m_star = h_on.reshape(18, B).argmin(axis=0)
            y = 1.0 + h_tg[m_star, np.arange(B)]
        else:
            y = 1.0 + h_tg.min(axis=0)
        y = y.astype(np.float32)
        y[(S == cube.SOLVED).all(axis=1)] = 0.0

        X = cube.encode(S)
        order = rng.permutation(B)
        lr = lr_at(i)
        losses = []
        for q in range(4):
            idx = order[q * B // 4:(q + 1) * B // 4]
            loss, g = mlp.loss_and_grads_dist(params, X[idx], y[idx])
            mlp.adam_step(params, g, opt, lr)
            losses.append(loss)

        if not np.isfinite(np.mean(losses)):
            print("NaN loss — aborting.", flush=True)
            save(params, i)
            return

        if (i + 1) % COPY_EVERY == 0:
            target = {k: v.copy() for k, v in params.items()}

        line = (f"iter {i:>5}  K {K:>2}  CE {np.mean(losses):7.4f}  "
                f"ymean {y.mean():5.2f}"
                f"{'  D' if use_double else ''}{f'  T{tta_m}' if tta_m else ''}"
                f"  {time.time() - t0:4.1f}s")
        if (i + 1) % COPY_EVERY == 0:
            line += "   h| " + h_probe(params, rng)
        print(line, flush=True)

        if i % CKPT_EVERY == 0 and i > 0:
            save(params, i)
        if os.path.exists(os.path.join(RUNS, "STOP")):
            print("STOP — saving.", flush=True)
            save(params, i)
            return

    save(params, max_iters - 1)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
