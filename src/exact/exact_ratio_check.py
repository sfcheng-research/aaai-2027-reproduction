"""Find the worst relative coalition overcharge at each arrival by Dinkelbach iteration with exact variable elimination."""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from src.paths import OUTPUT, RESULTS

from src.exact.exact_game_rerun import ExactCache, N, SEEDS, run_dsfap  # noqa: E402
from src.core.lazy_coalition import LazyCoalitionCache  # noqa: E402
from src.core.separation_dp import (_Factor, build_lane_factors,  # noqa: E402
                                    min_fill_order, separate_violation_dp)
from src.experiments.exp11_ffd_audit import check_canaries  # noqa: E402
from src.scenarios.scenario_flexible import STRUCTURES  # noqa: E402

OUT = OUTPUT / "exact"
TABLES = os.path.join(OUT, "exact_tables")


def max_ratio(agents, x, cache, lf, order, max_iter=100):
    """Exact max over nonempty C of sum_C x / v(C), with an attaining C."""
    # start from the best singleton and the grand coalition
    cands = [frozenset([a]) for a in agents] + [frozenset(agents)]
    best_C = max(cands, key=lambda C: sum(x[a] for a in C) / cache[C])
    r = sum(x[a] for a in best_C) / cache[best_C]
    vN = cache[frozenset(agents)]
    for it in range(max_iter):
        scaled = [_Factor(f.scope, f.table * r) for f in lf]
        val, combo = separate_violation_dp(agents, x, cache, order=order,
                                           lane_factors=scaled)
        if not combo or val <= 1e-9 * vN:
            return r, sorted(best_C), it
        C = frozenset(combo)
        r_new = sum(x[a] for a in C) / cache[C]
        if r_new <= r * (1 + 1e-12):
            return r, sorted(best_C), it
        r, best_C = r_new, C
    raise RuntimeError("Dinkelbach did not converge")


def cell(args):
    name, seed = args
    check_canaries()
    label, gen, _dense = STRUCTURES[name]
    fw, _ = gen(n=N, seed=seed)

    ffd = LazyCoalitionCache(fw, threads=1, solver="ffd")
    steps_f, _, _ = run_dsfap(ffd, N)
    ex = ExactCache(fw)
    steps_x, pre_x, _ = run_dsfap(ex, N)

    os.makedirs(TABLES, exist_ok=True)
    np.savez_compressed(os.path.join(TABLES, f"{name}_{seed}.npz"),
                        **{tl: arr for tl, arr in ex._tl_costs.items()})
    meta = {"members": ex._tl_members,
            "x_ffd": [s["x"] for s in steps_f],
            "x_exact": [s["x"] for s in steps_x],
            "phi_exact": [s["phi"] for s in steps_x],
            "sub_pct_ffd": [s["sub_pct"] for s in steps_f],
            "sub_pct_exact": [s["sub_pct"] for s in steps_x]}
    with open(os.path.join(TABLES, f"{name}_{seed}.json"), "w") as f:
        json.dump(meta, f, default=str)

    rows = []
    for t in range(N):
        agents = list(range(t + 1))
        lf, scopes = build_lane_factors(agents, ex)
        order, _ = min_fill_order(agents, scopes)
        rf, Cf, itf = max_ratio(agents, steps_f[t]["x"], ex, lf, order)
        rx, Cx, itx = max_ratio(agents, steps_x[t]["x"], ex, lf, order)
        rows.append({"t": t + 1, "ffd_overcharge_pct": 100 * (rf - 1),
                     "ffd_argmax": Cf, "ffd_iters": itf,
                     "exact_overcharge_pct": 100 * (rx - 1),
                     "exact_iters": itx})
    worst = max(rows, key=lambda r: r["ffd_overcharge_pct"])
    rec = {"structure": name, "label": label, "seed": seed,
           "exact_precompute_s": pre_x,
           "ffd_max_overcharge_pct": worst["ffd_overcharge_pct"],
           "ffd_worst_t": worst["t"], "ffd_worst_coalition": worst["ffd_argmax"],
           "ffd_steps_overcharged": sum(1 for r in rows
                                        if r["ffd_overcharge_pct"] > 1e-7),
           "exact_max_overcharge_pct": max(r["exact_overcharge_pct"]
                                           for r in rows),
           "final_sub_pct_ffd": steps_f[-1]["sub_pct"],
           "final_sub_pct_exact": steps_x[-1]["sub_pct"],
           "steps": rows}
    print(f"{label[:14]:14s} seed {seed}: FFD alloc max overcharge "
          f"{rec['ffd_max_overcharge_pct']:.4f}% at t={worst['t']} "
          f"|C|={len(worst['ffd_argmax'])} ({rec['ffd_steps_overcharged']} steps) "
          f"| exact alloc {rec['exact_max_overcharge_pct']:.2e}% "
          f"| pre {pre_x:.0f}s", flush=True)
    return rec


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    cells = [(s, seed) for s in ["A_top_heavy", "B_fragmented"] for seed in SEEDS]
    t0 = time.time()
    with Pool(workers) as pool:
        recs = pool.map(cell, cells, chunksize=1)
    summary = {}
    for s in ["B_fragmented", "A_top_heavy"]:
        rs = [r for r in recs if r["structure"] == s]
        summary[s] = {
            "ffd_max_overcharge_pct": max(r["ffd_max_overcharge_pct"] for r in rs),
            "ffd_cells_overcharged": sum(1 for r in rs
                                         if r["ffd_max_overcharge_pct"] > 1e-7),
            "ffd_steps_overcharged": sum(r["ffd_steps_overcharged"] for r in rs),
            "ffd_worst": max(((r["ffd_max_overcharge_pct"], r["seed"],
                               r["ffd_worst_t"], len(r["ffd_worst_coalition"]))
                              for r in rs)),
            "exact_max_overcharge_pct": max(r["exact_max_overcharge_pct"]
                                            for r in rs),
            "exact_precompute_s_max": max(r["exact_precompute_s"] for r in rs),
        }
    out = {"experiment": "Exact maximum relative overcharge (Dinkelbach + VE)",
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "total_wall_s": time.time() - t0, "summary": summary, "cells": recs}
    path = os.path.join(OUT, "exact_ratio_check.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps(summary, indent=1))
    print(f"saved {path} in {out['total_wall_s']:.0f}s")


if __name__ == "__main__":
    main()
