"""
Perimeter search + neural beam (bidirectional-lite).

Idea: the DAVI net is only well-calibrated within ~11-12 moves of solved.
Instead of asking the beam to reach the single solved state (~depth 17-18 for
a random cube), precompute the full BFS ball of radius D around solved
(D=5 -> 621,649 states, seconds to build, move rules only).  The forward beam
then just has to hit ANY perimeter state — a target ~600k wide sitting
entirely inside the net's calibrated radius — and we walk down the perimeter
to solved.  Solution = forward path + walk-down (<= D extra moves).

Everything stays neural + move rules: the perimeter is breadth-first
enumeration, the guidance is the net, and solutions are verified explicitly.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import mlp
from neural_solve import _hashes, _path

PERIM_D = 5
def _perim_file(D):
    return os.path.join(HERE, "runs", f"perimeter_d{D}.npz")
PERIM_FILE = _perim_file(PERIM_D)

# known cumulative BFS counts (verified twice this project, engine-independent)
_EXPECTED_TOTAL = {5: 621_649, 6: 8_240_087}


def build_perimeter(D=PERIM_D):
    t0 = time.time()
    cur = cube.SOLVED[None, :].copy()
    all_h = [_hashes(cur)]
    all_d = [np.zeros(1, dtype=np.uint8)]
    seen = np.sort(all_h[0])
    for d in range(1, D + 1):
        CH = np.concatenate([cur[:, cube.PERMS[m]] for m in range(18)])
        hs = _hashes(CH)
        uh, idx = np.unique(hs, return_index=True)
        pos = np.searchsorted(seen, uh)
        pos_c = np.clip(pos, 0, len(seen) - 1)
        new = seen[pos_c] != uh
        keep = idx[new]
        cur = CH[keep]
        kh = hs[keep]
        all_h.append(kh)
        all_d.append(np.full(len(kh), d, dtype=np.uint8))
        seen = np.sort(np.concatenate([seen, kh]))
        print(f"  perimeter depth {d}: {len(kh):,} new  ({time.time()-t0:.0f}s)",
              flush=True)
    H = np.concatenate(all_h)
    Dp = np.concatenate(all_d)
    if D in _EXPECTED_TOTAL:
        assert len(H) == _EXPECTED_TOTAL[D], \
            f"BFS count mismatch: {len(H):,} vs expected {_EXPECTED_TOTAL[D]:,}"
    order = np.argsort(H)
    H, Dp = H[order], Dp[order]
    path = _perim_file(D)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, hashes=H, depths=Dp)
    print(f"  perimeter saved: {len(H):,} states <= depth {D}  ({time.time()-t0:.0f}s)")
    return H, Dp


def load_perimeter(D=PERIM_D):
    path = _perim_file(D)
    if os.path.exists(path):
        d = np.load(path)
        return d["hashes"], d["depths"]
    return build_perimeter(D)


def _lookup(PH, PD, hs):
    """Perimeter depth for each hash, or 255 if absent."""
    pos = np.searchsorted(PH, hs)
    pos_c = np.clip(pos, 0, len(PH) - 1)
    out = np.where(PH[pos_c] == hs, PD[pos_c], 255)
    return out


def walk_down(state, PH, PD):
    """Greedy descent through perimeter depths to solved.  None if hash lied."""
    s = state.copy()
    d = int(_lookup(PH, PD, _hashes(s[None, :]))[0])
    if d == 255:
        return None
    moves = []
    for step in range(d, 0, -1):
        CH = np.stack([s[cube.PERMS[m]] for m in range(18)])
        dd = _lookup(PH, PD, _hashes(CH))
        cand = np.flatnonzero(dd == step - 1)
        if cand.size == 0:
            return None                       # hash collision artifact
        m = int(cand[0])
        moves.append(cube.MOVE_NAMES[m])
        s = CH[m]
    return moves if (s == cube.SOLVED).all() else None


def perimeter_beam(params, state, P, width=2048, max_depth=45, score_fn=None):
    """Returns (moves or None, nodes).  score_fn(states)->h overrides the net
    (used by the relay solver); default = params through mlp.forward."""
    PH, PD = P
    down = walk_down(state, PH, PD)           # already inside the perimeter?
    if down is not None:
        return down, 0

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

        hs = _hashes(CH)
        pd = _lookup(PH, PD, hs)
        hits = np.flatnonzero(pd < 255)
        if hits.size:
            for hi in hits[np.argsort(pd[hits])][:20]:   # shallowest first
                down = walk_down(CH[hi], PH, PD)
                if down is not None:
                    fwd = _path(levels + [(par, mv)], int(hi))
                    return fwd + down, nodes

        _, first = np.unique(hs, return_index=True)
        new = np.fromiter((hs[j] not in seen for j in first), bool, len(first))
        keep = first[new]
        if keep.size == 0:
            return None, nodes
        if score_fn is not None:
            h = score_fn(CH[keep])
        else:
            h = mlp.forward(params, cube.encode(CH[keep]))
        if keep.size > width:
            keep = keep[np.argpartition(h, width)[:width]]
        frontier = CH[keep]
        seen.update(_hashes(frontier).tolist())
        levels.append((par[keep], mv[keep]))
    return None, nodes


if __name__ == "__main__":
    P = load_perimeter()
    import neural_solve
    params = neural_solve.load(os.path.join(HERE, "runs", "ckpt_latest.npz"))
    rng = np.random.default_rng(99)
    for k in (12, 20, 30):
        S, _ = cube.scramble_batch(2, k, rng, fixed=True)
        for j in range(2):
            t0 = time.time()
            sol, nodes = perimeter_beam(params, S[j], P, width=2048)
            ok = sol is not None and bool(
                (cube.apply_moves(S[j], sol) == cube.SOLVED).all())
            print(f"k={k}  solved={ok}  len={len(sol) if sol else None}  "
                  f"{time.time()-t0:.1f}s")
