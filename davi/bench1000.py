"""
The DeepCubeA-protocol benchmark: 1,000 UNIFORM-random cubes (twophase
randomize() — uniform over the group, valid by construction; stronger than
deep scramble walks), solved with the shipping config, every solution
machine-verified.  Records HTM and QTM lengths + kociemba reference.

Usage: bench1000.py [--width=4096] [--n=1000] [--tag=w4096]
Writes runs/bench1000_<tag>.json (incremental every 50 cubes).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import bidir_solve
import neural_solve


def uniform_states(n, seed=123):
    import twophase.cubie as cb
    rng = np.random.default_rng(seed)
    # twophase randomize() uses python's random module internally in some
    # versions; derive states via its own randomize for uniformity.
    import random as pyrandom
    pyrandom.seed(int(seed))
    out = np.empty((n, 54), dtype=np.int8)
    for i in range(n):
        cc = cb.CubieCube()
        cc.randomize()
        fs = cc.to_facelet_cube().to_string()
        out[i] = [cube.FACES.index(c) for c in fs]
    return out


def main():
    args = sys.argv[1:]

    def opt(name, default):
        return next((a.split("=", 1)[1] for a in args if a.startswith(f"--{name}=")),
                    default)

    width = int(opt("width", "4096"))
    n = int(opt("n", "1000"))
    tag = opt("tag", f"w{width}")
    out_path = os.path.join(HERE, "runs", f"bench1000_{tag}.json")

    params = neural_solve.load(os.path.join(HERE, "runs2_dt4", "ckpt_latest.npz"))
    P = bidir_solve.load_perimeter(6)
    S = uniform_states(n)

    try:
        import kociemba

        def ref_len(state):
            return len(kociemba.solve("".join(cube.FACES[c] for c in state)).split())
    except Exception:
        ref_len = None

    rows = []
    t_start = time.time()
    for i in range(n):
        t0 = time.time()
        sol, nodes = bidir_solve.perimeter_beam(params, S[i], P, width=width)
        dt = time.time() - t0
        ok = sol is not None and bool(
            (cube.apply_moves(S[i], sol) == cube.SOLVED).all())
        rows.append({
            "ok": bool(ok),
            "htm": len(sol) if ok else None,
            "qtm": (sum(2 if m.endswith("2") else 1 for m in sol) if ok else None),
            "t": round(dt, 2),
            "ref": (ref_len(S[i]) if ref_len else None),
        })
        if (i + 1) % 50 == 0:
            okr = [r for r in rows if r["ok"]]
            print(f"{i+1:>5}/{n}  solved {len(okr)}/{i+1}  "
                  f"htm_mean {np.mean([r['htm'] for r in okr]):.2f}  "
                  f"t_mean {np.mean([r['t'] for r in rows]):.1f}s  "
                  f"elapsed {(time.time()-t_start)/60:.0f}min", flush=True)
            with open(out_path, "w") as f:
                json.dump({"width": width, "n_done": i + 1, "rows": rows}, f)

    okr = [r for r in rows if r["ok"]]
    summary = {
        "width": width, "n": n,
        "solve_rate": len(okr) / n,
        "htm_mean": float(np.mean([r["htm"] for r in okr])),
        "htm_median": float(np.median([r["htm"] for r in okr])),
        "htm_std": float(np.std([r["htm"] for r in okr])),
        "qtm_mean": float(np.mean([r["qtm"] for r in okr])),
        "qtm_median": float(np.median([r["qtm"] for r in okr])),
        "ref_mean": (float(np.mean([r["ref"] for r in rows if r["ref"]]))
                     if ref_len else None),
        "t_mean": float(np.mean([r["t"] for r in rows])),
        "t_median": float(np.median([r["t"] for r in rows])),
    }
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f)
    print("\nSUMMARY:", json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
