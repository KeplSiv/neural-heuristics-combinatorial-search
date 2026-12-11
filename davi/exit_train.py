"""
Expert-iteration DAVI (ExIt): standard value-iteration targets PLUS tight
distance labels distilled from the solver's own solutions.

Every SOLVE_EVERY iters, the current net + perimeter-beam solves a few random
cubes.  A solution of length L gives every state s_i along its path a label
L - i (an upper bound on true distance; near-tight because perimeter-beam
solutions are near-optimal).  Those states go into a replay buffer that is
mixed into every training batch.  This teleports training signal from the
deep region (d 15-18) that plain VI reaches only by slow outward propagation —
the mechanism behind the h(30) plateau at ~11.4.

Search improves the net; the net improves search.  Still move-rules-only.

Usage: exit_train.py [max_iters]      (resumes from runs_exit/ckpt_latest.npz;
                                       seeds from runs/ckpt_latest.npz)
Stop early: create runs_exit/STOP.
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
import bidir_solve
from neural_solve import _hashes

RUNS = os.path.join(HERE, "runs_exit")
os.makedirs(RUNS, exist_ok=True)
CKPT = os.path.join(RUNS, "ckpt_latest.npz")
SEED_CKPT = os.path.join(HERE, "runs", "ckpt_latest.npz")

B           = 5000
KMAX        = 30
COPY_EVERY  = 25
CKPT_EVERY  = 25
SOLVE_EVERY = 10      # harvest solutions every N iters
SOLVES_PER  = 4
BUF_MIX     = 1000    # buffer samples mixed into each training batch
LR          = 2e-4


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


class Buffer:
    """Replay buffer of (state, tight label); keeps min label per state."""

    def __init__(self):
        self.states = np.empty((0, 54), dtype=np.int8)
        self.labels = np.empty(0, dtype=np.float32)
        self.index = {}

    def add_path(self, start_state, moves):
        s = start_state.copy()
        L = len(moves)
        add_s, add_l = [], []
        for i in range(L):
            lab = float(L - i)
            hs = int(_hashes(s[None, :])[0])
            j = self.index.get(hs)
            if j is None:
                self.index[hs] = len(self.states) + len(add_s)
                add_s.append(s.copy())
                add_l.append(lab)
            elif lab < self.labels[j]:
                self.labels[j] = lab
            s = s[cube.PERMS[cube.MOVE_NAMES.index(moves[i])]]
        if add_s:
            self.states = np.concatenate([self.states, np.stack(add_s)])
            self.labels = np.concatenate(
                [self.labels, np.array(add_l, dtype=np.float32)])

    def sample(self, n, rng):
        if len(self.states) == 0:
            return None, None
        idx = rng.integers(0, len(self.states), size=min(n, len(self.states)))
        return self.states[idx], self.labels[idx]


def main():
    max_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
    rng = np.random.default_rng()

    if not os.path.exists(CKPT):
        shutil.copy(SEED_CKPT, CKPT)          # seed from the DAVI baseline
        print(f"seeded from {SEED_CKPT}", flush=True)
    d = np.load(CKPT)
    params = {k: d[k].copy() for k in d.files if k != "_iter"}
    start = 0                                  # own iteration counter
    if "_exit_iter" in d.files:
        start = int(d["_exit_iter"]) + 1

    target = {k: v.copy() for k, v in params.items()}
    opt = mlp.adam_init(params)
    P = bidir_solve.load_perimeter()
    buf = Buffer()

    for i in range(start, max_iters):
        t0 = time.time()

        # ── harvest solutions with the CURRENT net ──
        if i % SOLVE_EVERY == 0:
            for _ in range(SOLVES_PER):
                k = int(rng.integers(16, 31))
                S, _ = cube.scramble_batch(1, k, rng, fixed=True)
                sol, _n = bidir_solve.perimeter_beam(params, S[0], P, width=1024)
                if sol is not None and \
                        (cube.apply_moves(S[0], sol) == cube.SOLVED).all():
                    buf.add_path(S[0], sol)

        # ── standard VI targets ──
        S, _ = cube.scramble_batch(B, KMAX, rng)
        CH = np.concatenate([S[:, cube.PERMS[m]] for m in range(18)])
        hc = mlp.forward(target, cube.encode(CH))
        np.maximum(hc, 0.0, out=hc)
        hc[(CH == cube.SOLVED).all(axis=1)] = 0.0
        y = (1.0 + hc.reshape(18, B).min(axis=0)).astype(np.float32)
        y[(S == cube.SOLVED).all(axis=1)] = 0.0

        # ── mix in buffer states with tight labels ──
        bs, bl = buf.sample(BUF_MIX, rng)
        if bs is not None:
            S = np.concatenate([S, bs])
            y = np.concatenate([y, bl])

        X = cube.encode(S)
        order = rng.permutation(len(y))
        losses = []
        for q in range(4):
            idx = order[q * len(y) // 4:(q + 1) * len(y) // 4]
            loss, g = mlp.loss_and_grads(params, X[idx], y[idx])
            mlp.adam_step(params, g, opt, LR)
            losses.append(loss)

        if not np.isfinite(np.mean(losses)):
            print("NaN loss — aborting.", flush=True)
            save(params, i)
            return

        if (i + 1) % COPY_EVERY == 0:
            target = {k: v.copy() for k, v in params.items()}

        line = (f"iter {i:>5}  loss {np.mean(losses):8.4f}  buf {len(buf.states):>6,}"
                f"  {time.time() - t0:4.1f}s")
        if (i + 1) % COPY_EVERY == 0:
            line += "   h| " + h_probe(params, rng)
        print(line, flush=True)

        if i % CKPT_EVERY == 0 and i > 0:
            d2 = dict(params)
            d2["_exit_iter"] = np.array(i)
            tmp = os.path.join(RUNS, "ckpt_tmp.npz")
            np.savez(tmp, **d2)
            os.replace(tmp, CKPT)
        if os.path.exists(os.path.join(RUNS, "STOP")):
            print("STOP file found — saving and exiting.", flush=True)
            save(params, i)
            return

    save(params, max_iters - 1)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
