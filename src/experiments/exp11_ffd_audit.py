"""Audit first-fit decreasing against exact arc-flow bin packing on the published samples."""
from src.paths import OUTPUT

import json
import os
import random
import time
from collections import defaultdict
from multiprocessing import Pool

from src.core.ffcp_solver import (CAPACITY, _ffd_count,
                                  solve_binpacking_arcflow)
from src.scenarios.scenario_flexible import STRUCTURES

OUT = OUTPUT / "exp11_ffd_audit"
N = 30
# Exact arc-flow costs ~80 ms per unpruned solve, so the audit is exhaustive
# where that is affordable and sampled where it is not. Exhaustive means the
# reported cost gap is a genuine bound over all 2^n coalitions and the Shapley
# gap is computable; sampled means an observed maximum and no Shapley gap.
PLAN = {
    "B_fragmented":  {"seeds": list(range(42, 52)), "sample": None},
    "A_top_heavy":   {"seeds": [42, 43, 44],        "sample": None},
    "C_homogeneous": {"seeds": list(range(42, 52)), "sample": 3_000},
}
SUBADD_PAIRS = 3_000    # disjoint coalition pairs sampled per instance
COAL_SAMPLE = 20_000    # coalitions sampled per instance for the coalition-level gap
WORKERS = 9
CPLEX_THREADS = 2       # WORKERS * CPLEX_THREADS = the machine's core count


# --------------------------------------------------------------------------
# positive control
# --------------------------------------------------------------------------

def mt_l2(sizes, capacity=CAPACITY):
    """Martello-Toth L2 lower bound on the bin count.

    Used to certify FFD optimal without an ILP: L2 <= OPT <= FFD always, so
    FFD == L2 pins OPT exactly. It fires on ~40% of the lane subsets here and is
    validated against arc-flow by ``positive_control``."""
    s = sorted(sizes, reverse=True)
    best = -(-sum(s) // capacity)
    for k in sorted({0} | {x for x in s if x <= capacity // 2}):
        n1 = [x for x in s if x > capacity - k]
        n2 = [x for x in s if capacity - k >= x > capacity // 2]
        n3 = [x for x in s if capacity // 2 >= x >= k]
        free = len(n2) * capacity - sum(n2)
        best = max(best, len(n1) + len(n2)
                   + max(0, -(-(sum(n3) - free) // capacity)))
    return best


def _brute_force_bins(sizes, capacity=CAPACITY):
    """Exact minimum bin count by branch and bound. Tiny instances only."""
    items = sorted(sizes, reverse=True)
    best = [len(items)]

    def rec(i, bins):
        if len(bins) >= best[0]:
            return
        if i == len(items):
            best[0] = len(bins)
            return
        seen = set()
        for b in range(len(bins)):
            if bins[b] + items[i] <= capacity and bins[b] not in seen:
                seen.add(bins[b])
                bins[b] += items[i]
                rec(i + 1, bins)
                bins[b] -= items[i]
        bins.append(items[i])
        rec(i + 1, bins)
        bins.pop()

    rec(0, [])
    return best[0]


def positive_control(n_small=400, n_search=4000, seed=7):
    """(a) arc-flow == brute force; (b) FFD > optimal happens and is detected."""
    rnd = random.Random(seed)
    mismatches = []
    for _ in range(n_small):
        sizes = [rnd.randint(1, 29) for _ in range(rnd.randint(3, 9))]
        if solve_binpacking_arcflow(sizes, CAPACITY, 1, require_optimal=True) != _brute_force_bins(sizes):
            mismatches.append(sizes)

    witnesses = []
    for _ in range(n_search):
        sizes = [rnd.randint(1, 29) for _ in range(rnd.randint(8, 14))]
        ffd = _ffd_count(sizes, CAPACITY)
        opt = solve_binpacking_arcflow(sizes, CAPACITY, 1, require_optimal=True)
        if ffd > opt:
            witnesses.append({"sizes": sizes, "ffd": ffd, "arcflow": opt,
                              "brute": _brute_force_bins(sizes)})
            if len(witnesses) >= 3:
                break

    l2_violations = 0
    for _ in range(n_small):
        sizes = [rnd.randint(1, 29) for _ in range(rnd.randint(3, 20))]
        if mt_l2(sizes) > solve_binpacking_arcflow(sizes, CAPACITY, 1, require_optimal=True):
            l2_violations += 1

    ok = (not mismatches and witnesses and not l2_violations
          and all(w["arcflow"] == w["brute"] for w in witnesses))
    return {"passed": bool(ok), "n_brute_checked": n_small,
            "arcflow_vs_brute_mismatches": mismatches,
            "ffd_suboptimal_witnesses": witnesses,
            "n_l2_checked": n_small, "l2_above_optimum": l2_violations}


# --------------------------------------------------------------------------
# lane bookkeeping (mirrors lazy_coalition._compute_tl_cost)
# --------------------------------------------------------------------------

def lane_index(forwarders):
    """tl -> (sorted agents, {agent: volumes}, {agent: [container prices]})."""
    ships, boxes, agents = defaultdict(dict), defaultdict(dict), defaultdict(set)
    for i, f in enumerate(forwarders):
        for tl, vols in f.shipments.items():
            ships[tl].setdefault(i, []).extend(vols)
            agents[tl].add(i)
        for tl, svcs in f.services.items():
            prices = boxes[tl].setdefault(i, [])
            for svc in svcs:
                prices.extend([svc.cost] * svc.num_boxes)
            agents[tl].add(i)
    return {tl: (sorted(agents[tl]), ships.get(tl, {}), boxes.get(tl, {}))
            for tl in agents}


def _lane_cost(members, ships, boxes, bins_fn):
    """Cost on one lane for a member subset, or None if the lane is idle."""
    vols = [v for a in members for v in ships.get(a, ())]
    if not vols:
        return 0.0, 0
    prices = sorted(p for a in members for p in boxes.get(a, ()))
    k = bins_fn(vols)
    if len(prices) < k:
        raise ValueError(f"infeasible lane: need {k} containers, "
                         f"have {len(prices)}")
    return sum(prices[:k]), k


def _v_ffd(coalition, lanes):
    """v_FFD(C) built from the lane decomposition, computed on demand."""
    total = 0.0
    for members, ships, boxes in lanes:
        sub = [a for a in members if a in coalition]
        if sub:
            total += _lane_cost(sub, ships, boxes,
                                lambda v: _ffd_count(v, CAPACITY))[0]
    return total


# --------------------------------------------------------------------------
# per-instance audit
# --------------------------------------------------------------------------

# Instances where FFD provably exceeds the optimum (verified against brute force
# by ``positive_control``). Every worker re-solves them before auditing: a worker
# whose CPLEX is unusable returns the FFD upper bound silently, which would bias
# every gap toward zero, and these catch exactly that.
CANARIES = [([7, 18, 10, 26, 28, 5, 15, 6, 27, 4, 18, 29, 9], 8, 7),
            ([11, 20, 4, 9, 11, 7, 24, 6, 7, 2, 24, 5, 18], 6, 5),
            ([12, 14, 29, 8, 6, 10, 29, 23, 1, 29, 5, 11], 7, 6)]


def check_canaries():
    """Raise if the exact solver in this process is silently returning FFD."""
    for sizes, ffd, opt in CANARIES:
        got = solve_binpacking_arcflow(sizes, CAPACITY, 1, require_optimal=True)
        if got != opt or _ffd_count(sizes, CAPACITY) != ffd:
            raise RuntimeError(
                f"exact bin-packing canary failed: {sizes} -> {got}, want {opt}")
    return True


def audit_cell(args):
    name, label, seed = args
    check_canaries()
    sample = PLAN[name]["sample"]
    gen = STRUCTURES[name][1]
    forwarders, _roles = gen(n=N, seed=seed)
    index = lane_index(forwarders)
    rnd = random.Random(1000 + seed)
    t0 = time.time()

    ffd_fn = lambda v: _ffd_count(v, CAPACITY)
    counters = {"ilp": 0, "pruned": 0}

    def exact_fn(v):
        """Optimal bin count: skip the ILP where L2 already certifies FFD."""
        k = _ffd_count(v, CAPACITY)
        if k == mt_l2(v, CAPACITY):
            counters["pruned"] += 1
            return k
        counters["ilp"] += 1
        return solve_binpacking_arcflow(v, CAPACITY, CPLEX_THREADS, require_optimal=True)

    lane_rows, tables, n_nonoptimal = [], {}, 0
    worst = {"gap_pct": 0.0, "lane": None, "size": None}
    for tl, (members, ships, boxes) in sorted(index.items()):
        f = len(members)
        exhaustive = sample is None or (1 << f) <= sample
        if exhaustive:
            masks = range(1 << f)
        else:
            masks = [rnd.getrandbits(f) for _ in range(sample)]
        cost_ffd, cost_exact = {}, {}
        excess = defaultdict(int)
        for m in masks:
            sub = [members[k] for k in range(f) if m >> k & 1]
            c_f, k_f = _lane_cost(sub, ships, boxes, ffd_fn)
            c_x, k_x = _lane_cost(sub, ships, boxes, exact_fn)
            if k_x > k_f:            # exact above the FFD upper bound: impossible
                n_nonoptimal += 1
            cost_ffd[m], cost_exact[m] = c_f, c_x
            excess[k_f - k_x] += 1
            if c_x > 0:
                gap = 100.0 * (c_f - c_x) / c_x
                if gap > worst["gap_pct"]:
                    worst = {"gap_pct": gap, "lane": tl, "size": len(sub)}
        if exhaustive:
            tables[tl] = (members, cost_ffd, cost_exact)
        lane_rows.append({"lane": tl, "n_members": f, "exhaustive": exhaustive,
                          "n_subsets": len(cost_ffd),
                          "bin_excess": {str(k): v for k, v in sorted(excess.items())}})

    # grand coalition, from the same lane costs
    grand = set(range(N))
    g_ffd = g_exact = 0.0
    for tl, (members, ships, boxes) in sorted(index.items()):
        sub = [a for a in members if a in grand]
        g_ffd += _lane_cost(sub, ships, boxes, ffd_fn)[0]
        g_exact += _lane_cost(sub, ships, boxes, exact_fn)[0]

    # Coalition-level gap, the quantity the paper's claim is about. A per-lane
    # relative gap bounds it, but very loosely: one extra container on a
    # two-agent lane is a large fraction of that lane and a tiny fraction of
    # v(C). Needs both cost tables on every lane, so exhaustive cells only.
    coal_max = coal_mean = None
    n_coalitions = 0
    if len(tables) == len(index):
        lane_masks = list(tables.values())
        sampled = [frozenset(range(N))]
        sampled += [frozenset([i]) for i in range(N)]
        sampled += [frozenset(range(k)) for k in range(1, N)]   # arrival prefixes
        while len(sampled) < COAL_SAMPLE:
            sampled.append(frozenset(i for i in range(N) if rnd.random() < 0.5))
        gaps = []
        for C in sampled:
            vf = vx = 0.0
            for members, cost_ffd, cost_exact in lane_masks:
                m = 0
                for k, a in enumerate(members):
                    if a in C:
                        m |= 1 << k
                vf += cost_ffd[m]
                vx += cost_exact[m]
            if vx > 0:
                gaps.append(100.0 * (vf - vx) / vx)
        coal_max, coal_mean = max(gaps), sum(gaps) / len(gaps)
        n_coalitions = len(gaps)

    # Shapley, only where every lane was enumerated exhaustively
    shapley_gap = None
    if len(tables) == len(index):
        phi_f, phi_x = defaultdict(float), defaultdict(float)
        for tl, (members, cost_ffd, cost_exact) in tables.items():
            for tgt, (pf, px) in _lane_shapley(members, cost_ffd, cost_exact).items():
                phi_f[tgt] += pf
                phi_x[tgt] += px
        shapley_gap = max(100.0 * abs(phi_f[i] - phi_x[i]) / phi_x[i]
                          for i in phi_x if phi_x[i] > 0)

    # subadditivity of the FFD game over sampled disjoint coalition pairs
    lanes = [(members, ships, boxes) for members, ships, boxes in index.values()]
    subadd = 0.0
    for _ in range(SUBADD_PAIRS):
        A, B = set(), set()
        for i in range(N):
            r = rnd.random()
            if r < 0.35:
                A.add(i)
            elif r < 0.70:
                B.add(i)
        if not A or not B:
            continue
        vu = _v_ffd(A | B, lanes)
        if vu <= 0:
            continue
        viol = 100.0 * (vu - _v_ffd(A, lanes) - _v_ffd(B, lanes)) / vu
        subadd = max(subadd, viol)

    return {"structure": name, "label": label, "seed": seed,
            "wall_s": time.time() - t0,
            "lane_cost_gap_pct_max": worst["gap_pct"],
            "lane_cost_gap_worst_at": {"lane": worst["lane"], "size": worst["size"]},
            "grand_cost_gap_pct": 100.0 * (g_ffd - g_exact) / g_exact,
            "coalition_gap_pct_max": coal_max,
            "coalition_gap_pct_mean": coal_mean,
            "n_coalitions_sampled": n_coalitions,
            "shapley_gap_pct_max": shapley_gap,
            "subadditivity_viol_pct_max": subadd,
            "all_lanes_exhaustive": len(tables) == len(index),
            "n_impossible_solves": n_nonoptimal,
            "n_ilp_solves": counters["ilp"],
            "n_l2_pruned": counters["pruned"],
            "canaries_ok": True,
            "lanes": lane_rows}


def _lane_shapley(members, cost_ffd, cost_exact):
    """Exact per-lane Shapley for both cost tables, by subset enumeration."""
    f = len(members)
    fact = [1.0] * (f + 1)
    for k in range(1, f + 1):
        fact[k] = fact[k - 1] * k
    out = {}
    for k, agent in enumerate(members):
        bit = 1 << k
        acc_f = acc_x = 0.0
        for m in range(1 << f):
            if m & bit:
                continue
            s = bin(m).count("1")
            w = fact[s] * fact[f - s - 1] / fact[f]
            acc_f += w * (cost_ffd[m | bit] - cost_ffd[m])
            acc_x += w * (cost_exact[m | bit] - cost_exact[m])
        out[agent] = (acc_f, acc_x)
    return out


def main():
    print("positive control ...", flush=True)
    control = positive_control()
    print(f"  passed={control['passed']}  "
          f"mismatches={len(control['arcflow_vs_brute_mismatches'])}  "
          f"witnesses={len(control['ffd_suboptimal_witnesses'])}", flush=True)
    if not control["passed"]:
        raise SystemExit("positive control FAILED -- exact solver unusable")

    cells = [(name, STRUCTURES[name][0], seed)
             for name in PLAN for seed in PLAN[name]["seeds"]]
    t0 = time.time()
    with Pool(WORKERS) as pool:
        rows = pool.map(audit_cell, cells)
    for r in sorted(rows, key=lambda r: (r["structure"], r["seed"])):
        print(f"  {r['label'][:22]:22s} seed={r['seed']} "
              f"lane gap<={r['lane_cost_gap_pct_max']:.4f}% "
              f"grand={r['grand_cost_gap_pct']:.4f}% "
              f"shapley={r['shapley_gap_pct_max'] if r['shapley_gap_pct_max'] is None else round(r['shapley_gap_pct_max'], 4)} "
              f"subadd={r['subadditivity_viol_pct_max']:.4f}% "
              f"({r['wall_s']:.0f}s)", flush=True)

    agg = {}
    for name in PLAN:
        rs = [r for r in rows if r["structure"] == name]
        shap = [r["shapley_gap_pct_max"] for r in rs
                if r["shapley_gap_pct_max"] is not None]
        agg[name] = {
            "label": STRUCTURES[name][0],
            "exhaustive": all(r["all_lanes_exhaustive"] for r in rs),
            "lane_cost_gap_pct_max": max(r["lane_cost_gap_pct_max"] for r in rs),
            "grand_cost_gap_pct_max": max(r["grand_cost_gap_pct"] for r in rs),
            "coalition_gap_pct_max": (max(r["coalition_gap_pct_max"] for r in rs)
                                      if rs[0]["coalition_gap_pct_max"] is not None
                                      else None),
            "n_coalitions_sampled": sum(r["n_coalitions_sampled"] for r in rs),
            "shapley_gap_pct_max": max(shap) if shap else None,
            "subadditivity_viol_pct_max": max(r["subadditivity_viol_pct_max"]
                                              for r in rs),
            "n_impossible_solves": sum(r["n_impossible_solves"] for r in rs),
            "n_ilp_solves": sum(r["n_ilp_solves"] for r in rs),
            "n_l2_pruned": sum(r["n_l2_pruned"] for r in rs),
            "n_seeds": len(rs),
            "canaries_ok": all(r["canaries_ok"] for r in rs),
        }

    os.makedirs(OUT, exist_ok=True)
    out = {"experiment": "exp11_ffd_audit", "n_forwarders": N,
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "total_wall_s": time.time() - t0,
           "config": {"plan": PLAN, "subadd_pairs": SUBADD_PAIRS,
                      "cplex_threads": CPLEX_THREADS},
           "positive_control": control,
           "aggregates": agg, "per_cell": rows}
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\n--- summary")
    for name, a in agg.items():
        scope = (f"exhaustive, {a['n_seeds']} seeds (a bound)" if a["exhaustive"]
                 else f"sampled, {a['n_seeds']} seeds (observed max)")
        print(f"{a['label'][:24]:24s} lane<= {a['lane_cost_gap_pct_max']:.4f}%  "
              f"coalition<= {a['coalition_gap_pct_max']}  "
              f"grand<= {a['grand_cost_gap_pct_max']:.4f}%  "
              f"shapley<= {a['shapley_gap_pct_max']}  "
              f"subadd<= {a['subadditivity_viol_pct_max']:.4f}%   [{scope}]")
    print(f"\nSaved {os.path.join(OUT, 'results.json')} "
          f"in {out['total_wall_s']:.0f}s")


if __name__ == "__main__":
    main()
