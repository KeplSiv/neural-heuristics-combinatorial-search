"""
Entirely-neural cube solver: batched beam search guided ONLY by the DAVI net.

Every level expands all 18 children of the whole frontier, scores them in one
batched forward pass, keeps the `width` lowest-h states.  Solutions are
verified by applying the returned moves with our own permutation engine.
kociemba is imported (if available) purely to print reference solution
lengths in the eval table — it plays no part in solving.

Usage:
  neural_solve.py [ckpt] [--width=2048] [--depths=5,8,11,14,17,20,25,30]
                  [--n=6] [--maxdepth=45]
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import mlp

_HASH = np.random.default_rng(12345).integers(-2**62, 2**62, size=54, dtype=np.int64)


def _hashes(S):
    with np.errstate(over="ignore"):
        return (S.astype(np.int64) * _HASH).sum(axis=1)


def load(ckpt):
    d = np.load(ckpt)
    return {k: d[k].copy() for k in d.files if k != "_iter"}


def beam_solve(params, state, width=2048, max_depth=45):
    """Returns (moves or None, nodes_expanded)."""
    if (state == cube.SOLVED).all():
        return [], 0
    frontier = state[None, :].copy()
    seen = set(_hashes(frontier).tolist())
    levels = []
    nodes = 0
    for _ in range(max_depth):
        n = len(frontier)
        CH = np.concatenate([frontier[:, cube.PERMS[m]] for m in range(18)])
        par = np.tile(np.arange(n), 18)
        mv = np.repeat(np.arange(18), n)
        nodes += len(CH)

        hit = np.flatnonzero((CH == cube.SOLVED).all(axis=1))
        if hit.size:
            levels.append((par, mv))
            return _path(levels, int(hit[0])), nodes

        hs = _hashes(CH)
        _, first = np.unique(hs, return_index=True)
        new = np.fromiter((hs[j] not in seen for j in first), bool, len(first))
        keep = first[new]
        if keep.size == 0:
            return None, nodes

        h = mlp.forward(params, cube.encode(CH[keep]))
        if keep.size > width:
            sub = np.argpartition(h, width)[:width]
            keep = keep[sub]
        frontier = CH[keep]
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
    return [cube.MOVE_NAMES[m] for m in reversed(moves)]


def main():
    args = sys.argv[1:]
    ckpt = args[0] if args and not args[0].startswith("--") else \
        os.path.join(HERE, "runs", "ckpt_latest.npz")

    def opt(name, default):
        return next((a.split("=", 1)[1] for a in args if a.startswith(f"--{name}=")),
                    default)

    width = int(opt("width", "2048"))
    depths = [int(x) for x in opt("depths", "5,8,11,14,17,20,25,30").split(",")]
    n = int(opt("n", "6"))
    maxd = int(opt("maxdepth", "45"))

    params = load(ckpt)
    d = np.load(ckpt)
    it = int(d["_iter"]) if "_iter" in d.files else -1
    print(f"ckpt iter {it}   width {width}   n {n} per depth\n")

    try:
        import kociemba

        def ref_len(state):
            return len(kociemba.solve("".join(cube.FACES[c] for c in state)).split())
    except Exception:
        ref_len = None

    rng = np.random.default_rng(7)
    med = lambda xs: (sorted(xs)[len(xs) // 2] if xs else -1)

    print(f"{'scramble_k':>10} {'solved':>8} {'len(med)':>9} {'ref(med)':>9} {'time(med)':>10}")
    for k in depths:
        S, _ = cube.scramble_batch(n, k, rng, fixed=True)
        res = []
        for j in range(n):
            t0 = time.time()
            sol, _nodes = beam_solve(params, S[j], width=width, max_depth=maxd)
            dt = time.time() - t0
            good = sol is not None and bool(
                (cube.apply_moves(S[j], sol) == cube.SOLVED).all())
            res.append((good, len(sol) if sol else -1, dt,
                        ref_len(S[j]) if ref_len else -1))
        ok = [r for r in res if r[0]]
        print(f"{k:>10} {len(ok):>5}/{n:<2} {med([r[1] for r in ok]):>9} "
              f"{med([r[3] for r in res]):>9} {med([r[2] for r in res]):>9.1f}s",
              flush=True)

    print("\nheuristic by scramble depth (mean±std):")
    for k in (1, 3, 5, 8, 12, 16, 20, 25, 30):
        S, _ = cube.scramble_batch(400, k, rng, fixed=True)
        h = mlp.forward(params, cube.encode(S))
        print(f"  k={k:>2}  h {h.mean():5.2f} ± {h.std():4.2f}")


if __name__ == "__main__":
    main()
