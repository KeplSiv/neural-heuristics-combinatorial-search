"""
Test-time symmetry averaging (TTA) for the DAVI heuristic.

The cube's distance function is invariant under the 48 whole-cube symmetries;
the net isn't.  Averaging h over m symmetric variants of a state reduces
prediction variance (deep std ~0.9) at m× inference cost.  Each symmetry, in
facelet space, is a (position permutation, color permutation) pair — derived
empirically from twophase's symCube conjugation and cached in sym48.npz.
"""
import itertools
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import mlp
from neural_solve import _hashes, _path

SYM_FILE = os.path.join(HERE, "sym48.npz")
DEFAULT_M_IDX = [0, 6, 12, 18, 24, 30, 36, 42]   # spread across the group


def _derive_syms():
    import twophase.cubie as cb
    import twophase.symmetries as sym
    rng = np.random.default_rng(0)

    def facelets(cc):
        return np.array([cube.FACES.index(c)
                         for c in cc.to_facelet_cube().to_string()], dtype=np.int8)

    def rand_cc():
        cc = cb.CubieCube()
        for _ in range(30):
            cc.multiply(cb.basicMoveCube[int(rng.integers(6))])
        return cc

    samples = [rand_cc() for _ in range(20)]
    X = np.stack([facelets(x) for x in samples])           # (J,54)

    S = sym.symCube
    SINV = []
    for s in S:
        inv = cb.CubieCube()
        s.inv_cubie_cube(inv)
        SINV.append(inv)

    pos_perms = np.empty((48, 54), dtype=np.int16)
    col_perms = np.empty((48, 6), dtype=np.int8)
    all_cmaps = [np.array(c, dtype=np.int8)
                 for c in itertools.permutations(range(6))]

    for i in range(48):
        Y = []
        for x in samples:
            a = cb.CubieCube(SINV[i].cp[:], SINV[i].co[:],
                             SINV[i].ep[:], SINV[i].eo[:])
            a.multiply(x)
            a.multiply(S[i])
            Y.append(facelets(a))
        Y = np.stack(Y)                                    # (J,54)
        found = False
        for carr in all_cmaps:
            M = carr[X]                                    # (J,54)
            eq = (M[:, :, None] == Y[:, None, :]).all(axis=0)   # (54 in,54 out)
            if eq.any(axis=0).all():
                p = eq.argmax(axis=0).astype(np.int16)
                if (carr[X[:, p]] == Y).all():
                    pos_perms[i], col_perms[i] = p, carr
                    found = True
                    break
        assert found, f"no (perm, colormap) for symmetry {i}"
    np.savez(SYM_FILE, pos=pos_perms, col=col_perms)
    return pos_perms, col_perms


def load_syms():
    if os.path.exists(SYM_FILE):
        d = np.load(SYM_FILE)
        return d["pos"], d["col"]
    return _derive_syms()


def h_tta(params, S, syms, m=8):
    """Mean h over m symmetric variants of each state in S (B,54)."""
    pos, col = syms
    idx = DEFAULT_M_IDX[:m]
    acc = np.zeros(len(S), dtype=np.float32)
    for i in idx:
        variant = col[i][S[:, pos[i]]]
        acc += mlp.forward(params, cube.encode(variant))
    return acc / len(idx)


def beam_solve_tta(params, state, syms, width=2048, max_depth=45, m=8):
    """neural_solve.beam_solve with symmetry-averaged scoring."""
    if (state == cube.SOLVED).all():
        return [], 0
    frontier = state[None, :].copy()
    seen = set(_hashes(frontier).tolist())
    levels = []
    nodes = 0
    for _ in range(max_depth):
        n = len(frontier)
        CH = np.concatenate([frontier[:, cube.PERMS[m_]] for m_ in range(18)])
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
        h = h_tta(params, CH[keep], syms, m=m)
        if keep.size > width:
            keep = keep[np.argpartition(h, width)[:width]]
        frontier = CH[keep]
        seen.update(_hashes(frontier).tolist())
        levels.append((par[keep], mv[keep]))
    return None, nodes


if __name__ == "__main__":
    t0 = time.time()
    syms = load_syms()
    print(f"48 symmetries derived/loaded ({time.time()-t0:.0f}s)")
    import neural_solve
    params = neural_solve.load(os.path.join(HERE, "runs", "ckpt_latest.npz"))
    rng = np.random.default_rng(5)
    # variance check: plain h std vs TTA h std on deep states
    for k in (12, 20, 30):
        S, _ = cube.scramble_batch(300, k, rng, fixed=True)
        h1 = mlp.forward(params, cube.encode(S))
        h8 = h_tta(params, S, syms, m=8)
        print(f"k={k:>2}  plain h {h1.mean():5.2f}±{h1.std():4.2f}   "
              f"TTA8 h {h8.mean():5.2f}±{h8.std():4.2f}")
