"""
Optimality audit — how far above shortest-path are our solutions?

For the paired benchmark scrambles (k=25,30), compare our recorded solution
lengths (bench_v2perim6wide.json) against per-instance best-known bounds from
kociemba run in anytime mode (long timeout, decreasing max_length until it
fails to improve).  Also report the population-level bound: random cubes are
distance 17/18 w.p. ~92%, so mean gap ~ our_mean - 17.7.

Not a proof of optimality (kociemba bounds are upper bounds); the proof-grade
audit needs a Korf/Rokicki optimal solver at C speed (future work).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import kociemba
import benchmark


def best_bound(state, budget_s=25.0):
    """Anytime kociemba: tightest solution length found within budget."""
    fs = "".join(cube.FACES[c] for c in state)
    best = len(kociemba.solve(fs).split())
    t0 = time.time()
    while time.time() - t0 < budget_s and best > 17:
        try:
            sol = kociemba.solve(fs, max_depth=best - 1,
                                 timeout=budget_s - (time.time() - t0))
            n = len(sol.split())
            if n < best:
                best = n
            else:
                break
        except Exception:
            break
    return best


def main():
    with open(os.path.join(HERE, "runs", "bench_v2perim6wide.json")) as f:
        bench = json.load(f)
    n = bench["n"]
    print(f"auditing {n}/depth solutions from v2+perim6 w16384\n")
    print(f"{'k':>4} {'ours':>5} {'bound':>6} {'gap':>4}")
    gaps = []
    for k_str, rows in bench["rows"].items():
        k = int(k_str)
        S = benchmark.scrambles_for(k, n)
        for j, row in enumerate(rows):
            if not row["ok"]:
                continue
            b = best_bound(S[j])
            gap = row["len"] - b
            gaps.append(gap)
            print(f"{k:>4} {row['len']:>5} {b:>6} {gap:>+4}", flush=True)
    gaps = np.array(gaps)
    print(f"\nvs best-known bounds: mean gap {gaps.mean():+.2f}  "
          f"median {np.median(gaps):+.1f}  at-or-below-bound {(gaps<=0).mean()*100:.0f}%")
    print(f"vs population optimal (17.7): mean gap "
          f"{np.mean([r['len'] for rows in bench['rows'].values() for r in rows if r['ok']]) - 17.7:+.2f}")
    print("\nNote: bounds are kociemba-anytime UPPER bounds — true optimal may be")
    print("lower, so real gaps are >= these. Proof-grade audit needs a compiled")
    print("optimal solver (Korf PDBs / Rokicki nxopt).")


if __name__ == "__main__":
    main()
