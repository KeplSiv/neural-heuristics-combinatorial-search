"""
Solution polishing — training-free post-processing that can only shorten.

Slide a window over the solution path; for each window (s_i .. s_j), find the
EXACT shortest path between its endpoints by meet-in-the-middle BFS (radius 4
each side => any replacement of length <= 8 is found).  If shorter than the
window, splice it in and restart.  Guaranteed valid (paths verified by
construction), guaranteed no longer than the input.

Usage as library:  polish(state, moves) -> shorter_moves
Smoke:             polish.py            (polishes a few v2 solutions)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
from neural_solve import _hashes

INVERSE = {}
for f in "URFDLB":
    INVERSE[f] = f + "'"
    INVERSE[f + "'"] = f
    INVERSE[f + "2"] = f + "2"


def _ball(state, radius):
    """BFS ball: hash -> (depth, parent_hash, move_idx_from_parent)."""
    h0 = int(_hashes(state[None, :])[0])
    info = {h0: (0, None, None)}
    frontier = [(state, h0)]
    for d in range(1, radius + 1):
        nxt = []
        for s, hs in frontier:
            CH = np.stack([s[cube.PERMS[m]] for m in range(18)])
            hh = _hashes(CH)
            for m in range(18):
                h = int(hh[m])
                if h not in info:
                    info[h] = (d, hs, m)
                    nxt.append((CH[m], h))
        frontier = nxt
    return info


def _walk_back(info, h):
    """Moves from ball centre to node h (forward direction)."""
    moves = []
    while True:
        d, ph, m = info[h]
        if ph is None:
            return list(reversed(moves))
        moves.append(m)
        h = ph


def solve_pair(A, B, radius=4):
    """Exact shortest move sequence A->B of length <= 2*radius, else None."""
    if (A == B).all():
        return []
    ball_a = _ball(A, radius)
    ball_b = _ball(B, radius)
    best = None
    for h, (da, _, _) in ball_a.items():
        e = ball_b.get(h)
        if e is not None:
            tot = da + e[0]
            if best is None or tot < best[0]:
                best = (tot, h)
    if best is None:
        return None
    _, h = best
    fwd = _walk_back(ball_a, h)                       # A -> meet
    bwd = _walk_back(ball_b, h)                       # B -> meet
    # reverse B-side: invert and flip order to get meet -> B
    back = [cube.MOVE_NAMES.index(INVERSE[cube.MOVE_NAMES[m]])
            for m in reversed(bwd)]
    return [cube.MOVE_NAMES[m] for m in fwd + back]


def polish(state, moves, window=8, radius=4, max_passes=6):
    """Iteratively splice shorter exact segments into a solution."""
    moves = list(moves)
    for _ in range(max_passes):
        states = [state.copy()]
        for mv in moves:
            states.append(states[-1][cube.PERMS[cube.MOVE_NAMES.index(mv)]])
        improved = False
        i = 0
        while i + 2 <= len(moves):
            j = min(i + window, len(moves))
            seg = solve_pair(states[i], states[j], radius)
            if seg is not None and len(seg) < j - i:
                moves = moves[:i] + seg + moves[j:]
                improved = True
                break                                  # recompute states
            i += 1
        if not improved:
            break
    return moves


if __name__ == "__main__":
    import time
    import neural_solve
    import bidir_solve
    params = neural_solve.load(os.path.join(HERE, "runs2_dt4", "ckpt_latest.npz"))
    P = bidir_solve.load_perimeter(6)
    rng = np.random.default_rng(31)
    for k in (17, 25, 30):
        S, _ = cube.scramble_batch(2, k, rng, fixed=True)
        for j in range(2):
            sol, _n = bidir_solve.perimeter_beam(params, S[j], P, width=4096)
            t0 = time.time()
            pol = polish(S[j], sol)
            ok = bool((cube.apply_moves(S[j], pol) == cube.SOLVED).all())
            print(f"k={k}: {len(sol)} -> {len(pol)} moves "
                  f"(verified={ok}, polish {time.time()-t0:.1f}s)")
