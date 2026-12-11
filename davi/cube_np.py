"""
Vectorized numpy Rubik's cube in facelet-permutation form.

Facelet order & colors follow the two-phase/kociemba URFDLB convention,
colors encoded 0..5 = U,R,F,D,L,B.  Move permutations are derived once from
RubikTwoPhase's cubie engine (correct by construction — no hand-coded
geometry) and cached in perms.npz next to this file.  After that, everything
here is pure numpy: applying a move is one fancy-index gather.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PERMS_FILE = os.path.join(HERE, "perms.npz")

FACES = "URFDLB"
MOVE_NAMES = [f + s for f in FACES for s in ("", "2", "'")]   # U,U2,U',R,...
FACE_OF = np.repeat(np.arange(6), 3)
SOLVED = np.repeat(np.arange(6, dtype=np.int8), 9)
EYE6 = np.eye(6, dtype=np.float32)


def _derive_perms():
    """Solve for the 54-facelet permutation of each quarter turn by matching
    facelet strings across random states pushed through twophase's engine."""
    import twophase.cubie as cb
    rng = np.random.default_rng(0)

    def facelets(cc):
        return np.array([FACES.index(c) for c in cc.to_facelet_cube().to_string()],
                        dtype=np.int8)

    def rand_cc():
        cc = cb.CubieCube()
        for _ in range(30):
            cc.multiply(cb.basicMoveCube[int(rng.integers(6))])
        return cc

    samples = [rand_cc() for _ in range(14)]
    before = np.stack([facelets(x) for x in samples])            # (J, 54)

    quarter = np.empty((6, 54), dtype=np.int16)
    for f in range(6):
        afters = []
        for x in samples:
            y = cb.CubieCube(x.cp[:], x.co[:], x.ep[:], x.eo[:])
            y.multiply(cb.basicMoveCube[f])
            afters.append(facelets(y))
        after = np.stack(afters)
        for i in range(54):
            k = np.flatnonzero((before == after[:, i:i + 1]).all(axis=0))
            assert k.size == 1, f"ambiguous mapping: face {f}, facelet {i}"
            quarter[f, i] = k[0]

    perms = np.empty((18, 54), dtype=np.int16)
    for f in range(6):
        p1 = quarter[f]
        p2 = p1[p1]
        perms[3 * f + 0] = p1          # X
        perms[3 * f + 1] = p2          # X2
        perms[3 * f + 2] = p2[p1]      # X'
    return perms


def _load_or_derive():
    if os.path.exists(PERMS_FILE):
        return np.load(PERMS_FILE)["perms"]
    perms = _derive_perms()
    np.savez(PERMS_FILE, perms=perms)
    return perms


PERMS = _load_or_derive()


def apply_moves(state, moves):
    s = state.copy()
    for name in moves:
        s = s[PERMS[MOVE_NAMES.index(name)]]
    return s


def encode(S):
    """(B,54) int -> (B,324) float32 one-hot."""
    return EYE6[S].reshape(len(S), 54 * 6)


def scramble_batch(B, K, rng, fixed=False):
    """B scrambled states.  Depth per row: K if fixed, else uniform 1..K.
    No two consecutive moves on the same face."""
    depths = np.full(B, K) if fixed else rng.integers(1, K + 1, size=B)
    S = np.tile(SOLVED, (B, 1))
    last_face = np.full(B, -1)
    for t in range(int(depths.max())):
        active = depths > t
        mv = rng.integers(0, 18, size=B)
        for _ in range(6):
            bad = active & (FACE_OF[mv] == last_face)
            if not bad.any():
                break
            mv[bad] = rng.integers(0, 18, size=int(bad.sum()))
        for m in range(18):
            rows = np.flatnonzero(active & (mv == m))
            if rows.size:
                S[rows] = S[rows][:, PERMS[m]]
        last_face[active] = FACE_OF[mv[active]]
    return S, depths


if __name__ == "__main__":
    import twophase.cubie as cb
    rng = np.random.default_rng(1)
    ok = True
    r = scramble_batch(1, 25, rng)[0][0]          # random state for identity tests
    for f in range(6):
        p1, p2, p3 = PERMS[3 * f], PERMS[3 * f + 1], PERMS[3 * f + 2]
        s = r.copy()
        for _ in range(4):
            s = s[p1]
        ok &= bool((s == r).all())                # X^4 = I
        ok &= bool((r[p1][p3] == r).all())        # X X' = I
        ok &= bool((r[p1][p1] == r[p2]).all())    # X X = X2
    s = r.copy()
    for _ in range(6):                            # (R U R' U')^6 = I
        for name in ("R", "U", "R'", "U'"):
            s = s[PERMS[MOVE_NAMES.index(name)]]
    ok &= bool((s == r).all())
    cc = cb.CubieCube()                           # cross-check vs twophase, 40 moves
    s = SOLVED.copy()
    for _ in range(40):
        m = int(rng.integers(18))
        f, q = divmod(m, 3)
        for _ in range(q + 1):
            cc.multiply(cb.basicMoveCube[f])
        s = s[PERMS[m]]
        ref = np.array([FACES.index(c) for c in cc.to_facelet_cube().to_string()],
                       dtype=np.int8)
        ok &= bool((s == ref).all())
    print("cube_np self-test:", "PASS" if ok else "FAIL")
