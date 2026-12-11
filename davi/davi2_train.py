"""
DAVI v2 — variance-reduced value-iteration targets.

Diagnosis (2026-07-09): the deep-value plateau (h(30) ~ 11.4) is a NOISE
EQUILIBRIUM, not a capacity limit.  VI propagates values outward at +1 per
step, but the target operator `1 + min over 18 children` is biased low by
~2 sigma when child estimates are noisy (extreme-value bias of min).  Growth
stalls where the +1 gain equals the bias.  The naive ExIt buffer (conflicting
upper-bound labels) RAISED the variance and sent the whole function into a
min-bias death spiral — reproduced and diagnosed in runs_exit.

Fixes here, both variance attacks, no buffer:
  --double   double-estimator targets: argmin child chosen by the ONLINE net,
             value of that child read from the TARGET net (double-Q trick).
  --tta=M    symmetry-average the target-net child evaluations over M of the
             48 cube symmetries (variance /= ~M).

Usage: davi2_train.py [max_iters] [--double] [--tta=M] [--tag=name]
Seeds from runs/ckpt_latest.npz into runs2_<tag>/; resumes if ckpt exists.
Stop early: create runs2_<tag>/STOP.
"""
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import mlp

B          = 5000
KMAX       = 30
COPY_EVERY = 25
CKPT_EVERY = 25
LR         = 2e-4


def h_probe(params, rng):
    outs = []
    for k in (1, 5, 8, 12, 16, 20, 25, 30):
        S, _ = cube.scramble_batch(300, k, rng, fixed=True)
        outs.append(f"{k}:{mlp.forward(params, cube.encode(S)).mean():.1f}")
    return " ".join(outs)


def main():
    args = sys.argv[1:]
    max_iters = int(args[0]) if args and not args[0].startswith("--") else 1000
    use_double = "--double" in args
    tta_m = next((int(a.split("=")[1]) for a in args if a.startswith("--tta=")), 0)
    tag = next((a.split("=")[1] for a in args if a.startswith("--tag=")),
               ("double" if use_double else "") + (f"tta{tta_m}" if tta_m else "")
               or "plain")

    runs = os.path.join(HERE, f"runs2_{tag}")
    os.makedirs(runs, exist_ok=True)
    ckpt = os.path.join(runs, "ckpt_latest.npz")
    if not os.path.exists(ckpt):
        shutil.copy(os.path.join(HERE, "runs", "ckpt_latest.npz"), ckpt)
        print(f"seeded from baseline", flush=True)

    d = np.load(ckpt)
    params = {k: d[k].copy() for k in d.files if not k.startswith("_")}
    start = int(d["_it2"]) + 1 if "_it2" in d.files else 0

    syms = None
    if tta_m:
        import symtta
        syms = symtta.load_syms()

    target = {k: v.copy() for k, v in params.items()}
    opt = mlp.adam_init(params)
    rng = np.random.default_rng()
    print(f"tag={tag} double={use_double} tta={tta_m} start={start}", flush=True)

    def eval_target(CH):
        """Target-net child values, optionally symmetry-averaged."""
        if not tta_m:
            return mlp.forward(target, cube.encode(CH))
        import symtta
        return symtta.h_tta(target, CH, syms, m=tta_m)

    for i in range(start, max_iters):
        t0 = time.time()
        S, _ = cube.scramble_batch(B, KMAX, rng)
        CH = np.concatenate([S[:, cube.PERMS[m]] for m in range(18)])
        solved_child = (CH == cube.SOLVED).all(axis=1)

        h_tg = eval_target(CH)
        np.maximum(h_tg, 0.0, out=h_tg)
        h_tg[solved_child] = 0.0
        h_tg = h_tg.reshape(18, B)

        if use_double:
            h_on = mlp.forward(params, cube.encode(CH))
            np.maximum(h_on, 0.0, out=h_on)
            h_on[solved_child] = 0.0
            m_star = h_on.reshape(18, B).argmin(axis=0)     # pick with online
            y = 1.0 + h_tg[m_star, np.arange(B)]            # value with target
        else:
            y = 1.0 + h_tg.min(axis=0)
        y = y.astype(np.float32)
        y[(S == cube.SOLVED).all(axis=1)] = 0.0

        X = cube.encode(S)
        order = rng.permutation(B)
        losses = []
        for q in range(4):
            idx = order[q * B // 4:(q + 1) * B // 4]
            loss, g = mlp.loss_and_grads(params, X[idx], y[idx])
            mlp.adam_step(params, g, opt, LR)
            losses.append(loss)

        if not np.isfinite(np.mean(losses)):
            print("NaN loss — aborting.", flush=True)
            return

        if (i + 1) % COPY_EVERY == 0:
            target = {k: v.copy() for k, v in params.items()}

        line = (f"iter {i:>5}  loss {np.mean(losses):8.4f}  ymean {y.mean():5.2f}"
                f"  {time.time() - t0:4.1f}s")
        if (i + 1) % COPY_EVERY == 0:
            line += "   h| " + h_probe(params, rng)
        print(line, flush=True)

        if i % CKPT_EVERY == 0 and i > 0:
            d2 = dict(params)
            d2["_it2"] = np.array(i)
            tmp = os.path.join(runs, "ckpt_tmp.npz")
            np.savez(tmp, **d2)
            os.replace(tmp, ckpt)
        if os.path.exists(os.path.join(runs, "STOP")):
            print("STOP — saving.", flush=True)
            d2 = dict(params)
            d2["_it2"] = np.array(i)
            np.savez(os.path.join(runs, "ckpt_tmp.npz"), **d2)
            os.replace(os.path.join(runs, "ckpt_tmp.npz"), ckpt)
            return

    d2 = dict(params)
    d2["_it2"] = np.array(max_iters - 1)
    np.savez(os.path.join(runs, "ckpt_tmp.npz"), **d2)
    os.replace(os.path.join(runs, "ckpt_tmp.npz"), ckpt)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
