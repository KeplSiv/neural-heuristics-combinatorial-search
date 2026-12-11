"""
Benchmark harness — every solver variant faces IDENTICAL scrambles
(per-depth fixed seeds), so comparisons are paired.

Usage:
  benchmark.py <variant> [--n=30] [--depths=5,8,11,14,17,20,25,30]
               [--width=4096] [--ckpt=runs/ckpt_latest.npz] [--tag=name]

Variants:
  beam   — plain neural beam (neural_solve.beam_solve)
  perim  — perimeter + neural beam (bidir_solve.perimeter_beam)
  tta    — beam with symmetry-averaged h, m=8 (symtta.beam_solve_tta)

Writes runs/bench_<tag>.json and prints a summary table.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import neural_solve


def scrambles_for(depth, n):
    rng = np.random.default_rng(1000 + depth)   # depth-keyed: identical across runs
    S, _ = cube.scramble_batch(n, depth, rng, fixed=True)
    return S


def main():
    args = sys.argv[1:]
    variant = args[0]

    def opt(name, default):
        return next((a.split("=", 1)[1] for a in args if a.startswith(f"--{name}=")),
                    default)

    n = int(opt("n", "30"))
    depths = [int(x) for x in opt("depths", "5,8,11,14,17,20,25,30").split(",")]
    width = int(opt("width", "4096"))
    ckpt = opt("ckpt", os.path.join(HERE, "runs", "ckpt_latest.npz"))
    if not os.path.isabs(ckpt):
        ckpt = os.path.join(HERE, ckpt)
    tag = opt("tag", variant)

    params = neural_solve.load(ckpt)

    perim_d = int(opt("perim", "5"))
    if variant == "beam":
        solve = lambda s: neural_solve.beam_solve(params, s, width=width)
    elif variant == "perim":
        import bidir_solve
        P = bidir_solve.load_perimeter(perim_d)
        solve = lambda s: bidir_solve.perimeter_beam(params, s, P, width=width)
    elif variant == "relay":
        import bidir_solve
        import davi4_relay
        P = bidir_solve.load_perimeter(perim_d)
        p2 = davi4_relay.load_params(
            os.path.join(HERE, "runs4_relay", "ckpt_latest.npz"))
        score = davi4_relay.make_relay_score(p2, P[0])
        solve = lambda s: bidir_solve.perimeter_beam(
            params, s, P, width=width, score_fn=score)
    elif variant == "tta":
        import symtta
        syms = symtta.load_syms()
        solve = lambda s: symtta.beam_solve_tta(params, s, syms, width=width, m=8)
    else:
        raise SystemExit(f"unknown variant {variant}")

    try:
        import kociemba

        def ref_len(state):
            return len(kociemba.solve("".join(cube.FACES[c] for c in state)).split())
    except Exception:
        ref_len = None

    print(f"variant {variant}  tag {tag}  ckpt {os.path.basename(ckpt)}  "
          f"width {width}  n {n}\n", flush=True)
    med = lambda xs: (float(np.median(xs)) if len(xs) else -1)

    results = {"variant": variant, "ckpt": os.path.basename(ckpt),
               "width": width, "n": n, "rows": {}}
    print(f"{'k':>4} {'solved':>8} {'len_med':>8} {'len_mean':>9} {'ref_med':>8} {'t_med':>7}")
    for k in depths:
        S = scrambles_for(k, n)
        rows = []
        for j in range(n):
            t0 = time.time()
            sol, nodes = solve(S[j])
            dt = time.time() - t0
            good = sol is not None and bool(
                (cube.apply_moves(S[j], sol) == cube.SOLVED).all())
            rows.append({"ok": bool(good), "len": (len(sol) if good else None),
                         "t": round(dt, 3),
                         "ref": (ref_len(S[j]) if ref_len else None)})
        results["rows"][str(k)] = rows
        okl = [r["len"] for r in rows if r["ok"]]
        print(f"{k:>4} {sum(r['ok'] for r in rows):>5}/{n:<3} {med(okl):>8.1f} "
              f"{(float(np.mean(okl)) if okl else -1):>9.1f} "
              f"{med([r['ref'] for r in rows if r['ref']]):>8.1f} "
              f"{med([r['t'] for r in rows]):>6.1f}s", flush=True)

    out = os.path.join(HERE, "runs", f"bench_{tag}.json")
    with open(out, "w") as f:
        json.dump(results, f)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
