"""
15-puzzle transfer test — does the cube pipeline's method (and its measured
phenomena) reappear on a different puzzle?

Same recipe as davi/: DAVI value iteration (targets = 1 + min over valid
children of frozen-net values, h(solved)=0), same trunk (1024-512), batched
beam search, h-by-depth probes.  Only the environment differs: sliding-tile
moves are conditional on the blank position (4 children max, edge-masked) —
NOT global permutations — so this file is self-contained rather than reusing
cube_np's PERMS machinery.

Things to watch for (the transfer claims):
  - calibration radius: h calibrated near solved, plateau beyond
  - plateau as noise equilibrium (min over 4 children → SMALLER min-bias than
    the cube's 18 → theory predicts a HIGHER relative plateau)
  - beam solves far beyond the calibrated radius

Notes: solved = [1..15, 0] (blank last).  Random-walk scrambles are always
solvable (parity preserved).  15-puzzle scale: avg optimal ~52.6 moves for
random states, God's number 80 — much deeper than the cube relative to the
net's reachable radius, so full-random solves may need large widths.

Usage:
  puzzle15.py selftest
  puzzle15.py train [iters=6000]          (resumes runs_p15/ckpt_latest.npz)
  puzzle15.py solve [--width=1024] [--n=8] [--depths=10,20,40,60,80,100]
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlp

RUNS = os.path.join(HERE, "runs_p15")
CKPT = os.path.join(RUNS, "ckpt_latest.npz")

SOLVED = np.array(list(range(1, 16)) + [0], dtype=np.int8)
B          = 5000
KMAX       = 100
COPY_EVERY = 25
SIZES      = [256, 1024, 512, 1]
# directions: 0=up,1=down,2=left,3=right (movement of the BLANK)
DR = np.array([-1, 1, 0, 0])
DC = np.array([0, 0, -1, 1])
REVERSE = np.array([1, 0, 3, 2])
DIR_NAMES = ["U", "D", "L", "R"]


def children(S):
    """All blank-moves of a batch.  Returns (4,B,16) states + (4,B) valid."""
    Bn = len(S)
    blank = np.argmax(S == 0, axis=1)
    r, c = blank // 4, blank % 4
    outs = np.repeat(S[None], 4, axis=0).copy()
    valid = np.zeros((4, Bn), dtype=bool)
    for d in range(4):
        ok = ((r + DR[d] >= 0) & (r + DR[d] < 4) &
              (c + DC[d] >= 0) & (c + DC[d] < 4))
        idx = np.flatnonzero(ok)
        if idx.size:
            nb = blank[idx] + DR[d] * 4 + DC[d]
            outs[d, idx, blank[idx]] = S[idx, nb]
            outs[d, idx, nb] = 0
        valid[d] = ok
    return outs, valid


def encode(S):
    """(B,16) tiles 0..15 -> one-hot (B,256)."""
    return np.eye(16, dtype=np.float32)[S].reshape(len(S), 256)


def scramble_batch(Bn, K, rng, fixed=False):
    depths = np.full(Bn, K) if fixed else rng.integers(1, K + 1, size=Bn)
    S = np.tile(SOLVED, (Bn, 1))
    last = np.full(Bn, -1)
    for t in range(int(depths.max())):
        active = depths > t
        outs, valid = children(S)
        # forbid immediate reversal
        rev_ok = valid.copy()
        has_last = last >= 0
        rev_ok[REVERSE[last[has_last]], np.flatnonzero(has_last)] = False
        # sample a valid direction per active row (vectorized inverse-CDF)
        w = rev_ok.T.astype(np.float64)          # (B,4)
        none_left = w.sum(axis=1) == 0           # can't happen (>=1 non-reverse), guard anyway
        if none_left.any():
            w[none_left] = valid.T[none_left]
        w /= w.sum(axis=1, keepdims=True)
        cdf = np.cumsum(w, axis=1)
        dsel = (cdf > rng.random((Bn_ := len(S), 1))).argmax(axis=1)
        for d in range(4):
            rows = np.flatnonzero(active & (dsel == d))
            if rows.size:
                S[rows] = outs[d, rows]
                last[rows] = d
    return S, depths


def h_probe(params, rng):
    outs = []
    for k in (2, 5, 10, 15, 20, 30, 40, 60, 80, 100):
        S, _ = scramble_batch(300, k, rng, fixed=True)
        outs.append(f"{k}:{mlp.forward(params, encode(S)).mean():.1f}")
    return " ".join(outs)


def train(max_iters):
    os.makedirs(RUNS, exist_ok=True)
    rng = np.random.default_rng()
    if os.path.exists(CKPT):
        d = np.load(CKPT)
        params = {k: d[k].copy() for k in d.files if k != "_iter"}
        start = int(d["_iter"]) + 1
        print(f"resumed from iter {start - 1}", flush=True)
    else:
        params = mlp.init(SIZES, seed=3)
        start = 0
    target = {k: v.copy() for k, v in params.items()}
    opt = mlp.adam_init(params)

    for i in range(start, max_iters):
        t0 = time.time()
        K = min(KMAX, 10 + i // 40)
        lr = 1e-3 if i < 800 else (5e-4 if i < 2500 else 2e-4)
        S, _ = scramble_batch(B, K, rng)
        CH, valid = children(S)                       # (4,B,16), (4,B)
        flat = CH.reshape(4 * B, 16)
        h = mlp.forward(target, encode(flat))
        np.maximum(h, 0.0, out=h)
        h[(flat == SOLVED).all(axis=1)] = 0.0
        h = h.reshape(4, B)
        h[~valid] = np.inf
        y = (1.0 + h.min(axis=0)).astype(np.float32)
        y[(S == SOLVED).all(axis=1)] = 0.0

        X = encode(S)
        order = rng.permutation(B)
        losses = []
        for q in range(4):
            idx = order[q * B // 4:(q + 1) * B // 4]
            loss, g = mlp.loss_and_grads(params, X[idx], y[idx])
            mlp.adam_step(params, g, opt, lr)
            losses.append(loss)
        if not np.isfinite(np.mean(losses)):
            print("NaN loss — aborting.", flush=True)
            return
        if (i + 1) % COPY_EVERY == 0:
            target = {k: v.copy() for k, v in params.items()}
        line = (f"iter {i:>5}  K {K:>3}  loss {np.mean(losses):8.4f}  "
                f"ymean {y.mean():5.2f}  {time.time() - t0:4.1f}s")
        if (i + 1) % COPY_EVERY == 0:
            line += "   h| " + h_probe(params, rng)
        print(line, flush=True)
        if i % 25 == 0 and i > 0:
            d2 = dict(params)
            d2["_iter"] = np.array(i)
            tmp = os.path.join(RUNS, "ckpt_tmp.npz")
            np.savez(tmp, **d2)
            os.replace(tmp, CKPT)
        if os.path.exists(os.path.join(RUNS, "STOP")):
            print("STOP — saving.", flush=True)
            break
    d2 = dict(params)
    d2["_iter"] = np.array(i)
    tmp = os.path.join(RUNS, "ckpt_tmp.npz")
    np.savez(tmp, **d2)
    os.replace(tmp, CKPT)
    print("done.", flush=True)


_HASH = np.random.default_rng(777).integers(-2**62, 2**62, size=16, dtype=np.int64)


def _hashes(S):
    with np.errstate(over="ignore"):
        return (S.astype(np.int64) * _HASH).sum(axis=1)


def beam_solve(params, state, width=1024, max_depth=160):
    if (state == SOLVED).all():
        return [], 0
    frontier = state[None, :].copy()
    seen = set(_hashes(frontier).tolist())
    levels = []
    nodes = 0
    for _ in range(max_depth):
        n = len(frontier)
        CH, valid = children(frontier)                 # (4,n,16)
        flat = CH.reshape(4 * n, 16)
        vmask = valid.reshape(4 * n)
        par = np.tile(np.arange(n), 4)
        mv = np.repeat(np.arange(4), n)
        nodes += int(vmask.sum())

        ok = np.flatnonzero(vmask)
        hit = ok[(flat[ok] == SOLVED).all(axis=1)]
        if hit.size:
            levels.append((par, mv))
            return _path(levels, int(hit[0])), nodes

        hs = _hashes(flat)
        cand = ok
        _, first = np.unique(hs[cand], return_index=True)
        cand = cand[first]
        new = np.fromiter((hs[j] not in seen for j in cand), bool, len(cand))
        keep = cand[new]
        if keep.size == 0:
            return None, nodes
        h = mlp.forward(params, encode(flat[keep]))
        if keep.size > width:
            keep = keep[np.argpartition(h, width)[:width]]
        frontier = flat[keep]
        seen.update(_hashes(frontier).tolist())
        levels.append((par[keep], mv[keep]))
    return None, nodes


def _path(levels, hit):
    par, mv = levels[-1]
    moves = [int(mv[hit])]
    i = int(par[hit])
    for par, mv in reversed(levels[:-1]):
        moves.append(int(mv[i]))
        i = int(par[i])
    return [DIR_NAMES[m] for m in reversed(moves)]


def apply_moves(state, moves):
    s = state[None, :].copy()
    for name in moves:
        outs, valid = children(s)
        d = DIR_NAMES.index(name)
        assert valid[d, 0], "invalid move in solution"
        s = outs[d]
    return s[0]


def selftest():
    rng = np.random.default_rng(0)
    ok = True
    # move + reverse = identity, from random states
    S, _ = scramble_batch(50, 30, rng)
    outs, valid = children(S)
    for d in range(4):
        idx = np.flatnonzero(valid[d])
        back, bvalid = children(outs[d, idx])
        rd = REVERSE[d]
        ok &= bool(bvalid[rd].all())
        ok &= bool((back[rd] == S[idx]).all())
    # solved corner blank -> exactly 2 valid moves
    _, v = children(SOLVED[None, :])
    ok &= int(v[:, 0].sum()) == 2
    # scramble depth-1 states are 1 move from solved
    S1, _ = scramble_batch(20, 1, rng, fixed=True)
    outs, valid = children(S1)
    near = ((outs == SOLVED).all(axis=2) & valid).any(axis=0)
    ok &= bool(near.all())
    print("puzzle15 self-test:", "PASS" if ok else "FAIL")
    return ok


def solve_eval(args):
    def opt(name, default):
        return next((a.split("=", 1)[1] for a in args if a.startswith(f"--{name}=")),
                    default)
    width = int(opt("width", "1024"))
    n = int(opt("n", "8"))
    depths = [int(x) for x in opt("depths", "10,20,40,60,80,100").split(",")]
    d = np.load(CKPT)
    params = {k: d[k].copy() for k in d.files if k != "_iter"}
    print(f"ckpt iter {int(d['_iter'])}  width {width}\n")
    rng = np.random.default_rng(11)
    med = lambda xs: (float(np.median(xs)) if len(xs) else -1)
    print(f"{'k':>4} {'solved':>8} {'len_med':>8} {'t_med':>7}")
    for k in depths:
        S, _ = scramble_batch(n, k, rng, fixed=True)
        rows = []
        for j in range(n):
            t0 = time.time()
            sol, _nodes = beam_solve(params, S[j], width=width)
            dt = time.time() - t0
            good = sol is not None and bool((apply_moves(S[j], sol) == SOLVED).all())
            rows.append((good, len(sol) if good else -1, dt))
        okl = [r[1] for r in rows if r[0]]
        print(f"{k:>4} {sum(r[0] for r in rows):>5}/{n:<2} {med(okl):>8.1f} "
              f"{med([r[2] for r in rows]):>6.1f}s", flush=True)
    print("\nh by scramble depth:")
    rng2 = np.random.default_rng(12)
    for k in (5, 10, 20, 30, 40, 60, 80, 100):
        S, _ = scramble_batch(300, k, rng2, fixed=True)
        h = mlp.forward(params, encode(S))
        print(f"  k={k:>3}  h {h.mean():6.2f} ± {h.std():5.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        selftest()
    elif cmd == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 6000)
    elif cmd == "solve":
        solve_eval(sys.argv[2:])
    else:
        raise SystemExit(f"unknown command {cmd}")
