"""
Hardening suite for publication — every weak point from RESEARCH_LOG's honest
notes, one script, sequential arms, JSON-checkpointed after each arm.

Arms:
  A seeds       5-seed replication of plain DAVI @ saturation budget -> radius/ceiling +- std
  B knobs       3 seeds x (+double, +double+tta4) -> knob effect sizes with error bars
  C anchor      3 seeds x dense-anchor training -> speed-to-equilibrium replication
  D capacity    net-width ladder @ saturation budget -> ceiling(params): the missing axis
  E superflip   the known distance-20 state (+3 rotations): solve-rate/length at both widths
  F sigma       direct sibling-noise measurement -> quantitative test of the min-bias equilibrium
  G qtm         re-solve deep benchmark scrambles -> HTM and QTM lengths (metric-honest DeepCubeA comparison)
  H p15uniform  UNIFORM-random 15-puzzles (parity-valid) -> mean length vs known optimal avg 52.6

Usage: harden.py [arms]        e.g.  harden.py ABCD   (default: all)
Writes runs_harden/results.json incrementally (after each seed/width, not
just after each arm finishes).

Pause:  touch runs_harden/STOP     (checkpoints the in-progress seed, then
                                     exits nonzero within ~25 iters)
Resume: rm runs_harden/STOP && rerun the same harden.py / run_remote.sh
        command — completed arms, completed seeds within an arm, and the
        in-progress seed's training all resume from where they left off.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cube_np as cube
import mlp

RUNS = os.path.join(HERE, "runs_harden")
os.makedirs(RUNS, exist_ok=True)
OUT = os.path.join(RUNS, "results.json")
RESULTS = json.load(open(OUT)) if os.path.exists(OUT) else {}
STOP_FILE = os.path.join(RUNS, "STOP")
CKPT_EVERY = 25


class Paused(Exception):
    """Raised when runs_harden/STOP is seen; caught in main() to exit cleanly."""


def save():
    with open(OUT, "w") as f:
        json.dump(RESULTS, f, indent=1)


def log(msg):
    print(msg, flush=True)


def ckpt_path(tag):
    return os.path.join(RUNS, f"ckpt_{tag}.npz")


def save_ckpt(tag, params, it, **meta):
    """meta: extra scalars to persist (e.g. hit_iter=...); stored as _<name>."""
    d = dict(params)
    d["_iter"] = np.array(it)
    for k, v in meta.items():
        d[f"_{k}"] = np.array(-1 if v is None else v)
    tmp = os.path.join(RUNS, f"ckpt_tmp_{tag}.npz")
    np.savez(tmp, **d)
    os.replace(tmp, ckpt_path(tag))


def load_ckpt(tag):
    """Returns (params, start_iter, meta) — (None, 0, {}) if no checkpoint exists."""
    path = ckpt_path(tag)
    if not os.path.exists(path):
        return None, 0, {}
    d = np.load(path)
    params = {k: d[k].copy() for k in d.files if not k.startswith("_")}
    meta = {k[1:]: int(d[k]) for k in d.files if k.startswith("_") and k != "_iter"}
    return params, int(d["_iter"]) + 1, meta


def clear_ckpt(tag):
    path = ckpt_path(tag)
    if os.path.exists(path):
        os.remove(path)


PROBE_KS = list(range(1, 15)) + [16, 20, 25, 30]


def probe(params, rng):
    return {k: float(mlp.forward(params, cube.encode(
        cube.scramble_batch(400, k, rng, fixed=True)[0])).mean())
        for k in PROBE_KS}


def radius_of(pr):
    r = 0
    for k in range(1, 15):
        if pr[k] >= k - 1.0:
            r = k
        else:
            break
    return r


def train_plain(params, opt, target, iters, rng, lr=5e-4, hook=None, tag=None, start=0):
    """Plain DAVI iterations (fixed K=30). Returns params/target mutated.
    If tag is given: logs progress, checkpoints params every CKPT_EVERY iters
    under runs_harden/ckpt_<tag>.npz, and raises Paused (after checkpointing)
    if runs_harden/STOP appears. Pass start= to resume from a loaded checkpoint."""
    B = 5000
    t0 = time.time()
    for i in range(start, iters):
        S, _ = cube.scramble_batch(B, 30, rng)
        CH = np.concatenate([S[:, cube.PERMS[m]] for m in range(18)])
        hc = np.maximum(mlp.forward(target, cube.encode(CH)), 0.0)
        hc[(CH == cube.SOLVED).all(axis=1)] = 0.0
        y = (1.0 + hc.reshape(18, B).min(axis=0)).astype(np.float32)
        y[(S == cube.SOLVED).all(axis=1)] = 0.0
        X = cube.encode(S)
        order = rng.permutation(B)
        for q in range(4):
            idx = order[q * B // 4:(q + 1) * B // 4]
            _, g = mlp.loss_and_grads(params, X[idx], y[idx])
            mlp.adam_step(params, g, opt, lr)
        if (i + 1) % 25 == 0:
            for k in params:
                target[k] = params[k].copy()
            if hook:
                hook(i)
        if tag and (i + 1) % CKPT_EVERY == 0:
            rate = (time.time() - t0) / (i + 1 - start)
            log(f"  [{tag}] iter {i + 1}/{iters}  ({rate:.2f}s/iter, "
                f"{time.time() - t0:.0f}s elapsed, ~{rate * (iters - i - 1):.0f}s left)")
            save_ckpt(tag, params, i)
            if os.path.exists(STOP_FILE):
                log(f"  [{tag}] STOP file found — checkpointed at iter {i}, pausing.")
                raise Paused()
    if tag:
        save_ckpt(tag, params, iters - 1)   # left in place; caller clears once done with it


def train_knob(params, opt, target, iters, rng, lr=2e-4, double=True, tta_m=0, tag=None, start=0):
    B = 5000
    t0 = time.time()
    syms = None
    if tta_m:
        import symtta
        syms = symtta.load_syms()
    for i in range(start, iters):
        S, _ = cube.scramble_batch(B, 30, rng)
        CH = np.concatenate([S[:, cube.PERMS[m]] for m in range(18)])
        solved_child = (CH == cube.SOLVED).all(axis=1)
        if tta_m:
            import symtta
            h_tg = symtta.h_tta(target, CH, syms, m=tta_m)
        else:
            h_tg = mlp.forward(target, cube.encode(CH))
        np.maximum(h_tg, 0.0, out=h_tg)
        h_tg[solved_child] = 0.0
        h_tg = h_tg.reshape(18, B)
        if double:
            h_on = np.maximum(mlp.forward(params, cube.encode(CH)), 0.0)
            h_on[solved_child] = 0.0
            m_star = h_on.reshape(18, B).argmin(axis=0)
            y = (1.0 + h_tg[m_star, np.arange(B)]).astype(np.float32)
        else:
            y = (1.0 + h_tg.min(axis=0)).astype(np.float32)
        y[(S == cube.SOLVED).all(axis=1)] = 0.0
        X = cube.encode(S)
        order = rng.permutation(B)
        for q in range(4):
            idx = order[q * B // 4:(q + 1) * B // 4]
            _, g = mlp.loss_and_grads(params, X[idx], y[idx])
            mlp.adam_step(params, g, opt, lr)
        if (i + 1) % 25 == 0:
            for k in params:
                target[k] = params[k].copy()
        if tag and (i + 1) % CKPT_EVERY == 0:
            rate = (time.time() - t0) / (i + 1 - start)
            log(f"  [{tag}] iter {i + 1}/{iters}  ({rate:.2f}s/iter, "
                f"{time.time() - t0:.0f}s elapsed, ~{rate * (iters - i - 1):.0f}s left)")
            save_ckpt(tag, params, i)
            if os.path.exists(STOP_FILE):
                log(f"  [{tag}] STOP file found — checkpointed at iter {i}, pausing.")
                raise Paused()
    if tag:
        save_ckpt(tag, params, iters - 1)   # left in place; caller clears once done with it


# ── A: seed replication ────────────────────────────────────────────────────
def arm_A():
    if "A_seeds" in RESULTS:
        log("A: already complete, skipping")
        return
    partial = RESULTS.setdefault("A_seeds_partial", {"rows": []})
    rows = partial["rows"]
    done = {r["seed"] for r in rows}
    for seed in range(5):
        if seed in done:
            continue
        tag = f"A_seed{seed}"
        t0 = time.time()
        rng = np.random.default_rng(100 + seed)
        ck, start, _ = load_ckpt(tag)
        p = ck if ck is not None else mlp.init([324, 1024, 512, 1], seed=100 + seed)
        if ck is not None:
            log(f"A seed {seed}: resumed from iter {start}")
        tg = {k: v.copy() for k, v in p.items()}
        opt = mlp.adam_init(p)
        train_plain(p, opt, tg, 1200, rng, tag=tag, start=start)
        pr = probe(p, rng)
        rows.append({"seed": seed, "radius": radius_of(pr),
                     "ceiling": round(pr[30], 2), "min": round(time.time() - t0, 0) / 60})
        log(f"A seed {seed}: radius {rows[-1]['radius']} ceiling {rows[-1]['ceiling']}")
        np.savez(os.path.join(RUNS, f"seedA_{seed}.npz"), **p)
        clear_ckpt(tag)
        save()
    ce = [r["ceiling"] for r in rows]
    ra = [r["radius"] for r in rows]
    RESULTS["A_seeds"] = {"rows": rows,
                          "ceiling_mean": float(np.mean(ce)), "ceiling_std": float(np.std(ce)),
                          "radius_mean": float(np.mean(ra)), "radius_std": float(np.std(ra))}
    del RESULTS["A_seeds_partial"]
    save()


# ── B: knob effects with seeds ─────────────────────────────────────────────
def arm_B():
    if "B_knobs" in RESULTS:
        log("B: already complete, skipping")
        return
    partial = RESULTS.setdefault("B_knobs_partial", {"rows": []})
    rows = partial["rows"]
    done = {r["seed"] for r in rows}
    for seed in range(3):
        if seed in done:
            continue
        rng = np.random.default_rng(100 + seed)
        d = np.load(os.path.join(RUNS, f"seedA_{seed}.npz"))
        p = {k: d[k].copy() for k in d.files}
        base = probe(p, rng)[30]

        tag1 = f"B_seed{seed}_phase1"
        ck1, start1, _ = load_ckpt(tag1)
        if ck1 is not None:
            p = ck1
            log(f"B seed {seed} phase1: resumed from iter {start1}")
        tg = {k: v.copy() for k, v in p.items()}   # tg == p exactly at any checkpoint boundary
        opt = mlp.adam_init(p)                     # one Adam state carried across both phases
        train_knob(p, opt, tg, 400, rng, double=True, tta_m=0, tag=tag1, start=start1)
        after_d = probe(p, rng)[30]

        tag2 = f"B_seed{seed}_phase2"
        ck2, start2, _ = load_ckpt(tag2)
        if ck2 is not None:
            p = ck2
            tg = {k: v.copy() for k, v in p.items()}
            log(f"B seed {seed} phase2: resumed from iter {start2}")
        train_knob(p, opt, tg, 400, rng, double=True, tta_m=4, tag=tag2, start=start2)
        after_dt = probe(p, rng)[30]

        rows.append({"seed": seed, "base": round(base, 2),
                     "after_double": round(after_d, 2), "after_double_tta4": round(after_dt, 2)})
        log(f"B seed {seed}: {base:.2f} -> {after_d:.2f} -> {after_dt:.2f}")
        clear_ckpt(tag1)
        clear_ckpt(tag2)
        save()
    dd = [r["after_double"] - r["base"] for r in rows]
    dt = [r["after_double_tta4"] - r["after_double"] for r in rows]
    RESULTS["B_knobs"] = {"rows": rows,
                          "double_gain_mean": float(np.mean(dd)), "double_gain_std": float(np.std(dd)),
                          "tta_gain_mean": float(np.mean(dt)), "tta_gain_std": float(np.std(dt))}
    del RESULTS["B_knobs_partial"]
    save()


# ── C: dense-anchor speed replication ──────────────────────────────────────
def arm_C():
    import bidir_solve
    from neural_solve import _hashes
    PH, PD = bidir_solve.load_perimeter(6)

    def ball_depth(S_flat):
        hs = _hashes(S_flat)
        pos = np.clip(np.searchsorted(PH, hs), 0, len(PH) - 1)
        return np.where(PH[pos] == hs, PD[pos], 255)

    if "C_anchor" in RESULTS:
        log("C: already complete, skipping")
        return
    partial = RESULTS.setdefault("C_anchor_partial", {"rows": []})
    rows = partial["rows"]
    done = {r["seed"] for r in rows}
    B = 5000
    for seed in range(3):
        if seed in done:
            continue
        tag = f"C_seed{seed}"
        rng = np.random.default_rng(200 + seed)
        ck, start, meta = load_ckpt(tag)
        if ck is not None:
            p = ck
            hit_iter = None if meta.get("hit_iter", -1) < 0 else meta["hit_iter"]
            log(f"C seed {seed}: resumed from iter {start} (hit_iter={hit_iter})")
        else:
            p = mlp.init([324, 1024, 512, 1], seed=200 + seed)
            start = 0
            hit_iter = None
        tg = {k: v.copy() for k, v in p.items()}
        opt = mlp.adam_init(p)
        t0 = time.time()
        for i in range(start, 700):
            S, _ = cube.scramble_batch(B, 30, rng)
            CH = np.concatenate([S[:, cube.PERMS[m]] for m in range(18)])
            bd = ball_depth(CH)
            in_b = bd < 255
            h_tg = np.maximum(mlp.forward(tg, cube.encode(CH)), 0.0)
            h_tg[in_b] = bd[in_b]
            h_on = np.maximum(mlp.forward(p, cube.encode(CH)), 0.0)
            h_on[in_b] = bd[in_b]
            m_star = h_on.reshape(18, B).argmin(axis=0)
            y = (1.0 + h_tg.reshape(18, B)[m_star, np.arange(B)]).astype(np.float32)
            bs = ball_depth(S)
            y[bs < 255] = bs[bs < 255]
            X = cube.encode(S)
            order = rng.permutation(B)
            for q in range(4):
                idx = order[q * B // 4:(q + 1) * B // 4]
                _, g = mlp.loss_and_grads(p, X[idx], y[idx])
                mlp.adam_step(p, g, opt, 5e-4)
            if (i + 1) % 25 == 0:
                for k in p:
                    tg[k] = p[k].copy()
                c = probe(p, rng)[30]
                if hit_iter is None and c >= 10.5:
                    hit_iter = i + 1
            if (i + 1) % CKPT_EVERY == 0:
                rate = (time.time() - t0) / (i + 1 - start)
                log(f"  [{tag}] iter {i + 1}/700  ({rate:.2f}s/iter, "
                    f"{time.time() - t0:.0f}s elapsed, ~{rate * (700 - i - 1):.0f}s left)")
                save_ckpt(tag, p, i, hit_iter=hit_iter)
                if os.path.exists(STOP_FILE):
                    log(f"  [{tag}] STOP file found — checkpointed at iter {i}, pausing.")
                    raise Paused()
        final = probe(p, rng)[30]
        rows.append({"seed": seed, "iters_to_10.5": hit_iter, "final_700": round(final, 2)})
        log(f"C seed {seed}: reached 10.5 at iter {hit_iter}, final {final:.2f}")
        clear_ckpt(tag)
        save()
    RESULTS["C_anchor"] = {"rows": rows}
    del RESULTS["C_anchor_partial"]
    save()


# ── D: capacity ladder ─────────────────────────────────────────────────────
def arm_D():
    if "D_capacity" in RESULTS:
        log("D: already complete, skipping")
        return
    partial = RESULTS.setdefault("D_capacity_partial", {"rows": []})
    rows = partial["rows"]
    done = {r["width"] for r in rows}
    for w1, w2 in [(256, 128), (512, 256), (1024, 512), (2048, 1024)]:
        if w1 in done:
            continue
        tag = f"D_w{w1}"
        t0 = time.time()
        rng = np.random.default_rng(400 + w1)
        ck, start, _ = load_ckpt(tag)
        p = ck if ck is not None else mlp.init([324, w1, w2, 1], seed=400 + w1)
        if ck is not None:
            log(f"D width {w1}: resumed from iter {start}")
        tg = {k: v.copy() for k, v in p.items()}
        opt = mlp.adam_init(p)
        train_plain(p, opt, tg, 1200, rng, tag=tag, start=start)
        pr = probe(p, rng)
        nparams = sum(v.size for k, v in p.items() if k[0] in "Wb")
        rows.append({"width": w1, "params": int(nparams),
                     "radius": radius_of(pr), "ceiling": round(pr[30], 2),
                     "min": round((time.time() - t0) / 60, 1)})
        log(f"D width {w1}: params {nparams:,} radius {rows[-1]['radius']} "
            f"ceiling {rows[-1]['ceiling']} ({rows[-1]['min']}min)")
        clear_ckpt(tag)
        save()
    RESULTS["D_capacity"] = {"rows": rows}
    del RESULTS["D_capacity_partial"]
    save()


# ── E: superflip + rotations ───────────────────────────────────────────────
SUPERFLIP = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"


def arm_E():
    if "E_superflip" in RESULTS:
        log("E: already complete, skipping")
        return
    import bidir_solve
    import neural_solve
    params = neural_solve.load(os.path.join(HERE, "runs2_dt4", "ckpt_latest.npz"))
    P = bidir_solve.load_perimeter(6)
    s = cube.apply_moves(cube.SOLVED, SUPERFLIP.split())
    # verify superflip signature: exactly the 24 edge stickers differ from solved
    diff = int((s != cube.SOLVED).sum())
    log(f"E superflip applied: {diff} stickers differ (expect 24 = edges only)")
    states = [("superflip", s)]
    # 3 symmetry-rotated variants (distance-invariant)
    import symtta
    pos, col = symtta.load_syms()
    for i in (6, 12, 24):
        states.append((f"superflip_sym{i}", col[i][s[pos[i]]]))
    rows = []
    for name, st in states:
        for width in (4096, 16384):
            t0 = time.time()
            sol, _ = bidir_solve.perimeter_beam(params, st.astype(np.int8), P, width=width)
            ok = sol is not None and bool(
                (cube.apply_moves(st.astype(np.int8), sol) == cube.SOLVED).all())
            rows.append({"state": name, "width": width, "solved": ok,
                         "len": len(sol) if ok else None,
                         "t": round(time.time() - t0, 1)})
            log(f"E {name} w{width}: solved={ok} len={rows[-1]['len']} {rows[-1]['t']}s")
            if os.path.exists(STOP_FILE):
                log("  [E] STOP file found — pausing (this arm restarts from scratch on resume).")
                raise Paused()
    RESULTS["E_superflip"] = {"sticker_diff": diff, "rows": rows}
    save()


# ── F: sigma / equilibrium quantitative test ───────────────────────────────
def arm_F():
    if "F_sigma" in RESULTS:
        log("F: already complete, skipping")
        return
    import neural_solve
    params = neural_solve.load(os.path.join(HERE, "runs2_dt4", "ckpt_latest.npz"))
    rng = np.random.default_rng(7)
    out = {}
    for k in (20, 25, 30):
        S, _ = cube.scramble_batch(500, k, rng, fixed=True)
        CH = np.concatenate([S[:, cube.PERMS[m]] for m in range(18)])
        h = mlp.forward(params, cube.encode(CH)).reshape(18, 500)
        sib_std = float(h.std(axis=0).mean())
        emp_bias = float((h.mean(axis=0) - h.min(axis=0)).mean())
        out[str(k)] = {"sibling_std": round(sib_std, 3),
                       "empirical_min_gap": round(emp_bias, 3)}
        log(f"F k={k}: sibling std {sib_std:.3f}, mean-min gap {emp_bias:.3f} "
            f"(equilibrium predicts gap ~= 1 at plateau)")
    RESULTS["F_sigma"] = out
    save()


# ── G: QTM recount on deep benchmark scrambles ─────────────────────────────
def arm_G():
    if "G_qtm" in RESULTS:
        log("G: already complete, skipping")
        return
    import benchmark
    import bidir_solve
    import neural_solve
    params = neural_solve.load(os.path.join(HERE, "runs2_dt4", "ckpt_latest.npz"))
    P = bidir_solve.load_perimeter(6)
    rows = []
    for k in (25, 30):
        S = benchmark.scrambles_for(k, 15)
        for j in range(15):
            sol, _ = bidir_solve.perimeter_beam(params, S[j], P, width=16384)
            if sol is None:
                rows.append({"k": k, "htm": None, "qtm": None})
                continue
            htm = len(sol)
            qtm = sum(2 if m.endswith("2") else 1 for m in sol)
            rows.append({"k": k, "htm": htm, "qtm": qtm})
        log(f"G k={k} done")
        if os.path.exists(STOP_FILE):
            log("  [G] STOP file found — pausing (this arm restarts from scratch on resume).")
            raise Paused()
    htm = [r["htm"] for r in rows if r["htm"]]
    qtm = [r["qtm"] for r in rows if r["qtm"]]
    RESULTS["G_qtm"] = {"rows": rows, "htm_mean": float(np.mean(htm)),
                        "qtm_mean": float(np.mean(qtm))}
    log(f"G: HTM mean {np.mean(htm):.2f}  QTM mean {np.mean(qtm):.2f} "
        f"(DeepCubeA reports 21.5 in QTM-flavored metric)")
    save()


# ── H: uniform-random 15-puzzles vs known optimal average ─────────────────
def arm_H():
    if "H_p15uniform" in RESULTS:
        log("H: already complete, skipping")
        return
    import puzzle15 as p15
    d = np.load(p15.CKPT)
    params = {k: d[k].copy() for k in d.files if k != "_iter"}
    rng = np.random.default_rng(3)

    def uniform_state():
        while True:
            perm = rng.permutation(16)
            arr = np.array(perm, dtype=np.int8)
            # solvability: inversions of tiles (excluding blank) + blank row from bottom
            tiles = [t for t in perm if t != 0]
            inv = sum(1 for a in range(len(tiles)) for b in range(a + 1, len(tiles))
                      if tiles[a] > tiles[b])
            blank_row_from_bottom = 4 - (int(np.argmax(arr == 0)) // 4)
            if blank_row_from_bottom % 2 == 1:      # blank on odd row from bottom
                ok = inv % 2 == 0
            else:
                ok = inv % 2 == 1
            if ok and not (arr == p15.SOLVED).all():
                return arr

    rows = []
    for j in range(15):
        st = uniform_state()
        t0 = time.time()
        sol, _ = p15.beam_solve(params, st, width=2048, max_depth=200)
        ok = sol is not None and bool((p15.apply_moves(st, sol) == p15.SOLVED).all())
        rows.append({"solved": ok, "len": len(sol) if ok else None,
                     "t": round(time.time() - t0, 1)})
        log(f"H uniform {j}: solved={ok} len={rows[-1]['len']} {rows[-1]['t']}s")
        if os.path.exists(STOP_FILE):
            log("  [H] STOP file found — pausing (this arm restarts from scratch on resume).")
            raise Paused()
    ls = [r["len"] for r in rows if r["solved"]]
    RESULTS["H_p15uniform"] = {"rows": rows,
                               "solve_rate": sum(r["solved"] for r in rows) / len(rows),
                               "len_mean": (float(np.mean(ls)) if ls else None),
                               "known_optimal_avg": 52.6}
    log(f"H: solve {sum(r['solved'] for r in rows)}/15, mean len "
        f"{np.mean(ls) if ls else -1:.1f} vs optimal avg 52.6")
    save()


ARMS = {"A": arm_A, "B": arm_B, "C": arm_C, "D": arm_D,
        "E": arm_E, "F": arm_F, "G": arm_G, "H": arm_H}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ABCDEFGH"
    t0 = time.time()
    try:
        for a in which:
            log(f"\n===== ARM {a} =====")
            ARMS[a]()
            log(f"(elapsed {((time.time()-t0)/60):.0f} min)")
    except Paused:
        log(f"\nPAUSED after {(time.time()-t0)/60:.0f} min — progress saved.")
        log(f"Resume: rm {STOP_FILE} && {sys.argv[0]} {which}")
        sys.exit(1)
    log("\nALL ARMS COMPLETE")
