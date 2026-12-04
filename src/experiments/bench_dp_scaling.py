"""Figure 3b. CPU work for one exact elimination or exhaustive separation. The hollow dense point uses synthetic factors."""
from src.paths import OUTPUT

import json
import multiprocessing as mp
import os
import time

import numpy as np

from src.timing.reference.lazy_coalition import LazyCoalitionCache
from src.timing.reference.separation_dp import (lane_scopes, min_fill_order,
                                     separate_violation_dp, build_lane_factors,
                                     _Factor)
from src.core.shapley_decomposed import shapley_all
from src.scenarios.scenario_flexible import (gen_top_heavy, gen_fragmented,
                                             gen_homogeneous)

OUT = OUTPUT / "dp_scaling"

# The three exp2 market structures. Concentrated/Fragmented are sparse (15 lanes,
# bounded tw); Homogeneous is dense (3 hubs, tw grows with n).
STRUCTS = [("Concentrated", gen_top_heavy, False),
           ("Fragmented", gen_fragmented, False),
           ("Homogeneous", gen_homogeneous, True)]

# DP is timed everywhere; the exhaustive scan is run out to n=30 -- the largest
# size actually studied in the paper (exp2/exp3 v3) -- so the figure compares
# the two methods at the real problem size, not an extrapolation. The scan is
# parallelized (CPU time summed over workers) so n=30 (~3e9 coalitions,
# ~3000 CPU-s) finishes in ~a minute of wall-clock; timed once (on Concentrated)
# since the 2^n enumeration cost is essentially structure-independent.
DP_NS_SPARSE = [10, 15, 20, 22, 25, 30, 35, 40]
DP_NS_DENSE = [10, 15, 20, 25, 30, 35, 40]
# Scan runs only at sizes also in DP_NS_SPARSE (measure() is keyed off that grid).
SCAN_NS = [10, 15, 20, 22, 25, 30]

# For the dense (Homogeneous) structure the busiest hub absorbs ~0.7n agents, so
# the exact per-lane cost oracle (2^L FFD solves) and exact Shapley weights blow
# up well before the DP separation does: at n=40 the busiest lane holds 28 of 40
# agents -> 2^28 ~ 268M FFD solves just to build the oracle (hours), while the DP
# factor (2^tw=2^29, 4.3 GB) and its elimination arithmetic run in seconds.
# Panel (d) plots only the *separation* CPU time over a shared, precomputed cost
# oracle (the oracle build is excluded for BOTH methods). Since the separation
# arithmetic (numpy factor combine/maximize) depends only on factor SIZES
# (2^L, 2^tw), not on the cost VALUES, we measure it faithfully at the otherwise
# infeasible sizes by filling the lane factors with placeholder values instead
# of FFD-solving 2^L coalitions. Threshold: build the real oracle up to L below
# this, time the separation over a placeholder oracle at or above it.
PLACEHOLDER_L = 25     # n=35 dense (L=23) stays a full real solve; n=40 (L=28) not
# cores used per scan; CPU time is summed over workers, so this only affects
# wall-clock, not the plotted value. Small n run single-process to dodge pool
# spawn/pickling overhead.
SCAN_WORKERS = min(64, os.cpu_count() or 1)


def _lane_tables(cache, agent_list):
    pos = {a: i for i, a in enumerate(agent_list)}
    tables, bit_lanes = [], [[] for _ in agent_list]
    for tl in cache.lanes:
        members = sorted(cache.lane_agents(tl) & set(agent_list))
        if not members:
            continue
        li = len(tables)
        ct = [0.0] * (1 << len(members))
        for sm in range(1 << len(members)):
            S = [members[k] for k in range(len(members)) if (sm >> k) & 1]
            ct[sm] = cache.lane_cost(tl, S)
        for k, b in enumerate(pos[a] for a in members):
            bit_lanes[b].append((li, k))
        tables.append(ct)
    return tables, bit_lanes


# -- Exhaustive 2^n scan, parallel + drift-free --------------------------------
# Workers share the read-only tables/weights via a Pool initializer (one pickle
# per worker). Each worker scans a contiguous coalition-index range, maintaining
# the per-lane submasks incrementally but recomputing the float value v(C) and
# the weight sum from scratch every step (no running-float accumulation), so the
# maximum is drift-free and matches the DP to solver tolerance across 2^n terms.

_W = {}  # worker-global read-only data


def _init_worker(wv, tables, bit_lanes):
    _W["wv"], _W["tables"], _W["bit_lanes"] = wv, tables, bit_lanes


def _scan_range(bounds):
    """Max of f(C)=w*C - v(C) over coalition indices [lo, hi). Returns
    (local_best, cpu_seconds) -- cpu_seconds is this call's process CPU time, so
    summing over chunks recovers the total single-core work."""
    lo, hi = bounds
    t0 = time.process_time()
    wv, tables, bit_lanes = _W["wv"], _W["tables"], _W["bit_lanes"]
    nlanes = len(tables)

    # per-lane submask for the starting coalition = lo
    lane_sm = [0] * nlanes
    m, j = lo, 0
    while m:
        if m & 1:
            for li, k in bit_lanes[j]:
                lane_sm[li] ^= (1 << k)
        m >>= 1
        j += 1

    best = -1e300
    for i in range(lo, hi):
        if i > lo:                       # update submasks by the bits that flip
            c, b = (i - 1) ^ i, 0
            while c:
                if c & 1:
                    for li, k in bit_lanes[b]:
                        lane_sm[li] ^= (1 << k)
                c >>= 1
                b += 1
        wsum, m, j = 0.0, i, 0           # weight sum, recomputed fresh
        while m:
            if m & 1:
                wsum += wv[j]
            m >>= 1
            j += 1
        vc = 0.0                         # coalition cost, recomputed fresh
        for li in range(nlanes):
            vc += tables[li][lane_sm[li]]
        f = wsum - vc
        if f > best:
            best = f
    return best, time.process_time() - t0


def run_scan(wv, tables, bit_lanes, n, workers):
    """Exhaustive 2^n separation. Returns (best, cpu_s, wall_s, workers_used).
    cpu_s is the summed worker CPU time (total single-core work); wall_s is the
    elapsed time on `workers` cores."""
    total = 1 << n
    w = 1 if n <= 20 else workers        # tiny n: skip pool overhead
    bounds = [(k * total // w, (k + 1) * total // w) for k in range(w)]
    t0 = time.perf_counter()
    if w == 1:
        _init_worker(wv, tables, bit_lanes)
        res = [_scan_range(bounds[0])]
    else:
        with mp.Pool(w, initializer=_init_worker,
                     initargs=(wv, tables, bit_lanes)) as pool:
            res = pool.map(_scan_range, bounds)
    wall = time.perf_counter() - t0
    best = max(r[0] for r in res)
    cpu = sum(r[1] for r in res)
    return best, cpu, wall, w


# -- Per-n measurement ---------------------------------------------------------

def _placeholder_factors(scopes, seed=0):
    """Lane factors filled with placeholder values, built directly as numpy
    arrays (no 2^L Python loop / FFD solves). Separation runtime depends only on
    the factor SHAPES, so this measures the DP arithmetic faithfully at sizes
    where building the real cost oracle is infeasible."""
    rng = np.random.default_rng(seed)
    return [_Factor(scope, rng.standard_normal((2,) * len(scope)))
            for _tl, scope in scopes]


def measure(structure, gen, n, do_scan):
    fwds, _ = gen(n=n, seed=42)
    cache = LazyCoalitionCache(fwds, threads=1, solver="ffd")
    al = list(range(n))
    # Structural quantities are cheap (lane membership only, no cost oracle):
    # compute them first so we can decide whether the real oracle is feasible.
    scopes = lane_scopes(cache, al)
    order, tw = min_fill_order(al, scopes)
    max_lane = max((len(s) for _, s in scopes), default=0)
    placeholder = max_lane >= PLACEHOLDER_L

    if placeholder:
        # Time the separation arithmetic only (value-independent); skip the
        # infeasible 2^L oracle build and use placeholder weights/factors.
        lf = _placeholder_factors(scopes)
        phi = {a: float(v) for a, v in
               zip(al, np.random.default_rng(1).standard_normal(n))}
    else:
        cache.precompute_all()
        phi, _ = shapley_all(cache=cache, agents=al, l_max=99)
        lf, _ = build_lane_factors(al, cache)

    # process_time is stable for the deterministic numpy elimination; repeat the
    # cheap cases for robustness, run the very expensive ones (placeholder/large
    # tw, tens of CPU-s) once.
    reps = 1 if placeholder else 3
    dts = []
    for _ in range(reps):
        t = time.process_time()
        dval, _ = separate_violation_dp(al, phi, cache, order=order, lane_factors=lf)
        dts.append(time.process_time() - t)
    dp_t = min(dts)

    scan_rec = None
    if do_scan and not placeholder:
        tables, bit_lanes = _lane_tables(cache, al)
        wv = [phi[a] for a in al]
        reps = 3 if n <= 20 else 1       # CPU time is stable; repeat only cheap n
        sval, cpu, wall = 1e300, 1e300, None
        for _ in range(reps):
            sv, cp, wl, w_used = run_scan(wv, tables, bit_lanes, n, SCAN_WORKERS)
            sval = sv
            if cp < cpu:
                cpu, wall = cp, wl
        assert abs(sval - dval) < 1e-6, f"DP!=scan at n={n}: {sval} vs {dval}"
        scan_rec = {"n": n, "cpu_s": cpu, "wall_s": wall, "workers": w_used}

    rec = {"n": n, "tw": tw, "dp_s": dp_t, "max_lane": max_lane,
           "oracle": "placeholder" if placeholder else "exact"}
    tag = " [sep-only]" if placeholder else ""
    print(f"  {structure:<12} n={n:<3} tw={tw:<3} L={max_lane:<3} "
          f"DP={dp_t*1e3:.3f}ms{tag:<11} "
          f"scan={'%.2f CPU-s (%.1fs wall, %dw)' % (scan_rec['cpu_s'], scan_rec['wall_s'], scan_rec['workers']) if scan_rec else '--':>34}",
          flush=True)
    return rec, scan_rec


def main():
    print("DP-scaling benchmark: separation CPU time, DP (2^tw) vs 2^n scan")
    out = {"structures": {}, "scan": [], "scan_ns": SCAN_NS,
           "timing": "cpu_process_time"}
    for name, gen, dense in STRUCTS:
        ns = DP_NS_DENSE if dense else DP_NS_SPARSE
        recs = []
        for n in ns:
            do_scan = (name == "Concentrated") and (n in SCAN_NS)
            rec, scan_rec = measure(name, gen, n, do_scan)
            recs.append(rec)
            if scan_rec:
                out["scan"].append(scan_rec)
        out["structures"][name] = recs
        # save incrementally so a slow dense precompute can't lose earlier work
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "results.json"), "w") as f:
            json.dump(out, f, indent=2)
    print(f"Saved {os.path.join(OUT, 'results.json')}")


if __name__ == "__main__":
    main()
