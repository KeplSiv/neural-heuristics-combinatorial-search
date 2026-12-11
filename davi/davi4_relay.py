"""
Tablebase-anchored value function (relay v3) — exact DENSE values, no cliff.

v1 (fuzzy h1-shell anchor) stalled at 2.7: anchor noise + min = collapse.
v2 (exact ball, in-ball => 0) stalled at 5.3: zeroing the ball makes the
target DISCONTINUOUS — the net must carve an 8.24M-state jagged indicator
surface (a "d<=6" classifier), residual noise near it is large, and the min
operator propagates that noise outward as downward bias.

v3: paint the ball with its EXACT distances instead of zeros.  The perimeter
stores every state's true depth 0-6, so the training target becomes the real
distance function: exact dense supervision inside (8.24M states), Bellman
bootstrap outside — continuous everywhere, nothing jagged to carve.  The
propagation wavefront launches from a perfectly-calibrated 6-shell; if the
~11-12-unit radius law holds, calibration should reach ~6+11.5 ~ FULL RANGE.
h2 is then a complete drop-in heuristic (no offset, no relay stages).

Usage:  davi4_relay.py train [iters=4000]   -> runs4_relay/ckpt_latest.npz
Stop early: create runs4_relay/STOP.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import mlp
import bidir_solve
from neural_solve import _hashes

RUNS = os.path.join(HERE, "runs4_relay")
CKPT = os.path.join(RUNS, "ckpt_latest.npz")

B          = 5000
KMAX       = 30
PERIM_D    = 6
SIZES      = [324, 1024, 512, 1]
COPY_EVERY = 25
TTA_M      = 0        # set via --tta=M: symmetry-average target evals
_SYMS      = None


def load_params(path):
    d = np.load(path)
    return {k: d[k].copy() for k in d.files if not k.startswith("_")}


def make_relay_score(p2, PH, offset=None):
    """v3: h2 IS the full distance function — score with it directly.
    (Perimeter hits still terminate search before inside-values matter.)"""
    def score(S):
        return np.maximum(mlp.forward(p2, cube.encode(S)), 0.0)
    return score


def train(max_iters=4000):
    os.makedirs(RUNS, exist_ok=True)
    rng = np.random.default_rng()
    PH, PD = bidir_solve.load_perimeter(PERIM_D)

    def ball_depth(S_flat):
        """Exact depth 0-6 for in-ball states, 255 for outside."""
        hs = _hashes(S_flat)
        pos = np.clip(np.searchsorted(PH, hs), 0, len(PH) - 1)
        return np.where(PH[pos] == hs, PD[pos], 255)

    if os.path.exists(CKPT):
        d = np.load(CKPT)
        p2 = {k: d[k].copy() for k in d.files if k != "_iter"}
        start = int(d["_iter"]) + 1
        print(f"resumed from iter {start - 1}", flush=True)
    else:
        p2 = mlp.init(SIZES, seed=6)
        start = 0
    target2 = {k: v.copy() for k, v in p2.items()}
    opt = mlp.adam_init(p2)
    print(f"exact anchor: d<={PERIM_D} ball, {len(PH):,} states; double-estimator ON",
          flush=True)

    for i in range(start, max_iters):
        t0 = time.time()
        lr = 1e-3 if i < 600 else (5e-4 if i < 2000 else 2e-4)
        S, _ = cube.scramble_batch(B, KMAX, rng)
        CH = np.concatenate([S[:, cube.PERMS[m]] for m in range(18)])
        X_ch = cube.encode(CH)
        bd_ch = ball_depth(CH)                       # exact 0-6 or 255
        in_b = bd_ch < 255

        if TTA_M:
            import symtta
            global _SYMS
            if _SYMS is None:
                _SYMS = symtta.load_syms()
            h_tg = np.maximum(symtta.h_tta(target2, CH, _SYMS, m=TTA_M), 0.0)
        else:
            h_tg = np.maximum(mlp.forward(target2, X_ch), 0.0)
        h_tg[in_b] = bd_ch[in_b]                     # paint EXACT values
        h_tg = h_tg.reshape(18, B)

        h_on = np.maximum(mlp.forward(p2, X_ch), 0.0)   # double-estimator
        h_on[in_b] = bd_ch[in_b]
        m_star = h_on.reshape(18, B).argmin(axis=0)
        y = (1.0 + h_tg[m_star, np.arange(B)]).astype(np.float32)

        bd_s = ball_depth(S)                         # parents inside the ball:
        y[bd_s < 255] = bd_s[bd_s < 255]             # exact depth, not 0

        X_s = cube.encode(S)
        order = rng.permutation(B)
        losses = []
        for q in range(4):
            idx = order[q * B // 4:(q + 1) * B // 4]
            loss, g = mlp.loss_and_grads(p2, X_s[idx], y[idx])
            mlp.adam_step(p2, g, opt, lr)
            losses.append(loss)
        if not np.isfinite(np.mean(losses)):
            print("NaN loss — aborting.", flush=True)
            return
        if (i + 1) % COPY_EVERY == 0:
            target2 = {k: v.copy() for k, v in p2.items()}

        line = (f"iter {i:>5}  loss {np.mean(losses):8.4f}  ymean {y.mean():5.2f}"
                f"  {time.time() - t0:4.1f}s")
        if (i + 1) % COPY_EVERY == 0:
            outs = []
            for k in (8, 12, 16, 20, 25, 30):
                Sp, _ = cube.scramble_batch(300, k, rng, fixed=True)
                outs.append(f"{k}:{mlp.forward(p2, cube.encode(Sp)).mean():.1f}")
            line += "   h2| " + " ".join(outs)
        print(line, flush=True)

        if i % 25 == 0 and i > 0:
            d2 = dict(p2)
            d2["_iter"] = np.array(i)
            tmp = os.path.join(RUNS, "ckpt_tmp.npz")
            np.savez(tmp, **d2)
            os.replace(tmp, CKPT)
        if os.path.exists(os.path.join(RUNS, "STOP")):
            print("STOP — saving.", flush=True)
            break
    d2 = dict(p2)
    d2["_iter"] = np.array(i)
    tmp = os.path.join(RUNS, "ckpt_tmp.npz")
    np.savez(tmp, **d2)
    os.replace(tmp, CKPT)
    print("done.", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    TTA_M = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--tta=")), 0)
    cmd = args[0] if args else "train"
    if cmd == "train":
        train(int(args[1]) if len(args) > 1 else 4000)
