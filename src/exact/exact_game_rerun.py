"""Recompute both DSFAP trajectories on exact and heuristic costs, and compare their allocations at every step."""
import json
import os
import sys
import time
from multiprocessing import Pool

from src.core.ffcp_solver import CAPACITY, _ffd_count, solve_binpacking_arcflow
from src.core.lazy_coalition import LazyCoalitionCache
from src.core.separation_dp import (build_lane_factors, make_dp_separator,
                                    min_fill_order, separate_violation_dp)
from src.core.shapley_decomposed import ShapleyDecomposer
from src.core.subsidy_solver_v2 import solve_subsidy_lexicographic_v2
from src.experiments.exp11_ffd_audit import check_canaries, mt_l2
from src.scenarios.scenario_flexible import STRUCTURES

from src.paths import OUTPUT, RESULTS, finite_json
OUT = OUTPUT / "exact"
N = 30
SEEDS = list(range(42, 52))
STRUCTS = ["B_fragmented", "A_top_heavy"]   # Fragmented, Concentrated
SPARSE_L_MAX = 99                           # exact per-lane Shapley (as exp2_v3)
BIG = 1e15                                  # unary weight that forbids an agent


class ExactCache(LazyCoalitionCache):
    """LazyCoalitionCache whose lane costs use the bin-packing optimum n*_l."""

    def __init__(self, forwarders):
        super().__init__(forwarders, threads=1, solver="exact")
        self.n_ilp = 0
        self.n_pruned = 0
        self.n_impossible = 0

    def _exact_count(self, vols):
        k = _ffd_count(vols, CAPACITY)
        if k == mt_l2(vols, CAPACITY):      # L2 <= OPT <= FFD pins OPT
            self.n_pruned += 1
            return k
        self.n_ilp += 1
        opt = solve_binpacking_arcflow(vols, CAPACITY, 1, require_optimal=True)
        if opt > k:                         # above the FFD bound: impossible
            self.n_impossible += 1
        return opt

    def _compute_tl_cost(self, tl, agent_subset):
        # identical to LazyCoalitionCache._compute_tl_cost except the bin count
        if not agent_subset:
            return 0.0
        shipments = []
        for a in agent_subset:
            if a in self._tl_shipments[tl]:
                shipments.extend(self._tl_shipments[tl][a])
        if not shipments:
            return 0.0
        n_needed = self._exact_count(shipments)
        all_box_costs = []
        for a in agent_subset:
            if a in self._tl_services[tl]:
                for cost, count in self._tl_services[tl][a]:
                    all_box_costs.extend([cost] * count)
        all_box_costs.sort()
        if len(all_box_costs) < n_needed:
            raise ValueError(f"infeasible lane {tl}: need {n_needed}")
        return sum(all_box_costs[:n_needed])


def run_dsfap(cache, n):
    """exp2_v3.run_structure, sparse path. Returns (steps, precompute_s, mech_s)."""
    arrival = list(range(n))
    t0 = time.time()
    cache.precompute_all()
    pre_s = time.time() - t0
    decomposer = ShapleyDecomposer(cache, l_max=SPARSE_L_MAX)
    sep = make_dp_separator()
    prev, steps = None, []
    t1 = time.time()
    for t, j in enumerate(arrival):
        agents = arrival[:t + 1]
        Nt = frozenset(agents)
        phi = decomposer.add_agent(j)
        e, st = solve_subsidy_lexicographic_v2(
            agents, phi, cache, prev, mode="lazy", n_jobs=1, forwarders=None,
            worker_precompute=False, separator=sep)
        x = {a: phi[a] - e[a] for a in agents}
        vN = cache[Nt]
        E = sum(e.values())
        sa = sum(cache[frozenset({a})] for a in agents)
        steps.append({"t": t + 1, "phi": dict(phi), "e": dict(e), "x": x,
                      "vN": vN, "E": E, "sub_pct": 100.0 * E / vN,
                      "sav_pct": 100.0 * (sa - vN) / sa,
                      "n_cg": st["n_cg_iterations"]})
        prev = dict(x)
    return steps, pre_s, time.time() - t1


def max_violation(agents, x, cache):
    """Exact max over coalitions of sum_C x - v(C), by VE on cache's lane tables.

    Returns dict with: any_max (over all C incl. empty/full), proper_max and
    its coalition (over proper non-empty C), and the grand-coalition gap."""
    lf, scopes = build_lane_factors(agents, cache)
    order, width = min_fill_order(agents, scopes)
    w = {a: float(x[a]) for a in agents}
    viol, combo = separate_violation_dp(agents, w, cache, order=order,
                                        lane_factors=lf)
    full_gap = sum(w.values()) - cache[frozenset(agents)]
    if 0 < len(combo) < len(agents):
        proper, pc = viol, combo
    elif len(combo) == 0 or len(agents) == 1:
        # max over all C is attained by the empty set (value 0): no coalition,
        # proper or not, has a positive violation
        proper, pc = 0.0, ()
    else:
        # maximizer is N_t itself: best proper coalition misses some agent j
        proper, pc = float("-inf"), ()
        for j in agents:
            wj = dict(w)
            wj[j] = -BIG
            vj, cj = separate_violation_dp(agents, wj, cache, order=order,
                                           lane_factors=lf)
            if 0 < len(cj) < len(agents) and vj > proper:
                proper, pc = vj, cj
    vC = cache[frozenset(pc)] if pc else None
    return {"any_max": viol, "proper_max": proper, "proper_coal": list(pc),
            "proper_vC": vC, "full_gap": full_gap, "width": width}


def cell(args):
    name, seed = args
    check_canaries()                         # exact solver usable in this worker
    label, gen, is_dense = STRUCTURES[name]
    assert not is_dense
    fw, _roles = gen(n=N, seed=seed)

    ffd = LazyCoalitionCache(fw, threads=1, solver="ffd")
    steps_f, pre_f, mech_f = run_dsfap(ffd, N)

    ex = ExactCache(fw)
    steps_x, pre_x, mech_x = run_dsfap(ex, N)

    rows = []
    cons_viol_x = neg_e_x = 0
    for t in range(N):
        agents = list(range(t + 1))
        sf, sx = steps_f[t], steps_x[t]
        vN = sx["vN"]
        # (a) exact run certified in the exact game
        cx = max_violation(agents, sx["x"], ex)
        if t > 0:
            for a in agents[:-1]:
                if sx["x"][a] > steps_x[t - 1]["x"][a] + 1e-6:
                    cons_viol_x += 1
        neg_e_x += sum(1 for a in agents if sx["e"][a] < -1e-6)
        # (b) FFD allocation evaluated in the exact game
        cf = max_violation(agents, sf["x"], ex)
        sing = max((sf["x"][a] - ex[frozenset({a})]) / ex[frozenset({a})] * 100
                   for a in agents)
        cap = max((sf["x"][a] - sx["phi"][a]) / sx["phi"][a] * 100
                  for a in agents if sx["phi"][a] > 0)
        rows.append({
            "t": t + 1,
            "exact_sub_pct": sx["sub_pct"], "ffd_sub_pct": sf["sub_pct"],
            "exact_vN": vN, "ffd_vN": sf["vN"],
            "exact_run_any_max": cx["any_max"],
            "exact_run_any_max_rel_vN": cx["any_max"] / vN,
            "ffd_alloc_proper_max": cf["proper_max"],
            "ffd_alloc_proper_coal": cf["proper_coal"],
            "ffd_alloc_proper_vC": cf["proper_vC"],
            "ffd_alloc_proper_pct_vC": (100.0 * cf["proper_max"] / cf["proper_vC"]
                                        if cf["proper_vC"] else None),
            "ffd_alloc_proper_pct_vN": 100.0 * cf["proper_max"] / vN,
            "ffd_alloc_full_gap_pct_vN": 100.0 * cf["full_gap"] / vN,
            "ffd_alloc_singleton_max_pct": sing,
            "ffd_alloc_over_exact_shapley_max_pct": cap,
            "width": cx["width"],
        })

    final_x = steps_x[-1]["x"]
    final_f = steps_f[-1]["x"]
    charge_diff = max(abs(final_x[a] - final_f[a]) / final_f[a] * 100
                      for a in final_f if final_f[a] > 0)
    rec = {
        "structure": name, "label": label, "seed": seed,
        "ffd_final_sub_pct": steps_f[-1]["sub_pct"],
        "exact_final_sub_pct": steps_x[-1]["sub_pct"],
        "ffd_final_sav_pct": steps_f[-1]["sav_pct"],
        "exact_final_sav_pct": steps_x[-1]["sav_pct"],
        "ffd_final_vN": steps_f[-1]["vN"], "exact_final_vN": steps_x[-1]["vN"],
        "final_charge_max_rel_diff_pct": charge_diff,
        "exact_run_max_violation_abs": max(r["exact_run_any_max"] for r in rows),
        "exact_run_max_violation_rel_vN": max(r["exact_run_any_max_rel_vN"]
                                              for r in rows),
        "exact_run_consistency_violations": cons_viol_x,
        "exact_run_negative_subsidies": neg_e_x,
        "ffd_alloc_steps_with_proper_violation": sum(
            1 for r in rows if r["ffd_alloc_proper_max"] > 1e-6),
        "ffd_alloc_max_proper_pct_vC": max(
            (r["ffd_alloc_proper_pct_vC"] or 0.0) for r in rows),
        "ffd_alloc_max_proper_pct_vN": max(r["ffd_alloc_proper_pct_vN"]
                                           for r in rows),
        "ffd_alloc_max_full_gap_pct_vN": max(r["ffd_alloc_full_gap_pct_vN"]
                                             for r in rows),
        "ffd_alloc_max_singleton_pct": max(r["ffd_alloc_singleton_max_pct"]
                                           for r in rows),
        "ffd_alloc_max_over_exact_shapley_pct": max(
            r["ffd_alloc_over_exact_shapley_max_pct"] for r in rows),
        "exact_precompute_s": pre_x, "exact_mech_s": mech_x,
        "ffd_precompute_s": pre_f, "ffd_mech_s": mech_f,
        "exact_n_ilp": ex.n_ilp, "exact_n_pruned": ex.n_pruned,
        "exact_n_impossible": ex.n_impossible,
        "lane_entries": ex.num_computed,
        "steps": rows,
    }
    print(f"{label[:14]:14s} seed {seed}: sub FFD {rec['ffd_final_sub_pct']:.3f}% "
          f"exact {rec['exact_final_sub_pct']:.3f}% | exact-run maxviol "
          f"{rec['exact_run_max_violation_abs']:.2e} cons {cons_viol_x} | "
          f"FFD-in-exact proper {rec['ffd_alloc_max_proper_pct_vC']:.3f}%vC "
          f"sing {rec['ffd_alloc_max_singleton_pct']:.3f}% "
          f"full {rec['ffd_alloc_max_full_gap_pct_vN']:.3f}% | "
          f"pre {pre_x:.0f}s mech {mech_x:.1f}s ilp {ex.n_ilp}", flush=True)
    return rec


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    os.makedirs(OUT, exist_ok=True)
    tracked = json.load(open(os.path.join(RESULTS, "exp2_v3",
                                          "results.json")))
    cells = [(s, seed) for s in ["A_top_heavy", "B_fragmented"] for seed in SEEDS]
    t0 = time.time()
    with Pool(workers) as pool:
        recs = pool.map(cell, cells, chunksize=1)
    total = time.time() - t0

    summary = {}
    for s in STRUCTS:
        rs = sorted([r for r in recs if r["structure"] == s],
                    key=lambda r: r["seed"])
        trk = {r["seed"]: r["final_subsidy_pct"]
               for r in tracked["per_structure"][s]}
        dev = max(abs(r["ffd_final_sub_pct"] - trk[r["seed"]]) for r in rs)

        def ms(key):
            xs = [r[key] for r in rs]
            m = sum(xs) / len(xs)
            sd = (sum((v - m) ** 2 for v in xs) / (len(xs) - 1)) ** 0.5
            return m, sd

        summary[s] = {
            "label": rs[0]["label"], "n_seeds": len(rs),
            "ffd_vs_tracked_max_abs_dev_pctpt": dev,
            "ffd_final_sub_pct_mean_std": ms("ffd_final_sub_pct"),
            "exact_final_sub_pct_mean_std": ms("exact_final_sub_pct"),
            "ffd_final_sav_pct_mean_std": ms("ffd_final_sav_pct"),
            "exact_final_sav_pct_mean_std": ms("exact_final_sav_pct"),
            "exact_minus_ffd_sub_pctpt_minmax": (
                min(r["exact_final_sub_pct"] - r["ffd_final_sub_pct"] for r in rs),
                max(r["exact_final_sub_pct"] - r["ffd_final_sub_pct"] for r in rs)),
            "final_charge_max_rel_diff_pct": max(r["final_charge_max_rel_diff_pct"]
                                                 for r in rs),
            "exact_run_max_violation_abs": max(r["exact_run_max_violation_abs"]
                                               for r in rs),
            "exact_run_max_violation_rel_vN": max(
                r["exact_run_max_violation_rel_vN"] for r in rs),
            "exact_run_consistency_violations": sum(
                r["exact_run_consistency_violations"] for r in rs),
            "exact_run_negative_subsidies": sum(r["exact_run_negative_subsidies"]
                                                for r in rs),
            "ffd_alloc_cells_with_any_proper_violation": sum(
                1 for r in rs if r["ffd_alloc_steps_with_proper_violation"] > 0),
            "ffd_alloc_steps_with_proper_violation": sum(
                r["ffd_alloc_steps_with_proper_violation"] for r in rs),
            "ffd_alloc_max_proper_pct_vC": max(r["ffd_alloc_max_proper_pct_vC"]
                                               for r in rs),
            "ffd_alloc_max_proper_pct_vN": max(r["ffd_alloc_max_proper_pct_vN"]
                                               for r in rs),
            "ffd_alloc_max_full_gap_pct_vN": max(r["ffd_alloc_max_full_gap_pct_vN"]
                                                 for r in rs),
            "ffd_alloc_max_singleton_pct": max(r["ffd_alloc_max_singleton_pct"]
                                               for r in rs),
            "ffd_alloc_max_over_exact_shapley_pct": max(
                r["ffd_alloc_max_over_exact_shapley_pct"] for r in rs),
            "exact_precompute_s_mean_max": (
                sum(r["exact_precompute_s"] for r in rs) / len(rs),
                max(r["exact_precompute_s"] for r in rs)),
            "exact_mech_s_mean_max": (sum(r["exact_mech_s"] for r in rs) / len(rs),
                                      max(r["exact_mech_s"] for r in rs)),
            "ffd_precompute_s_mean": sum(r["ffd_precompute_s"] for r in rs) / len(rs),
            "ffd_mech_s_mean": sum(r["ffd_mech_s"] for r in rs) / len(rs),
            "exact_n_ilp": sum(r["exact_n_ilp"] for r in rs),
            "exact_n_impossible": sum(r["exact_n_impossible"] for r in rs),
            "widths": sorted({row["width"] for r in rs for row in r["steps"]}),
        }

    out = {"experiment": "Paired exact-game rerun", "n": N, "seeds": SEEDS,
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "workers": workers, "total_wall_s": total,
           "summary": summary, "cells": recs}
    path = os.path.join(OUT, "exact_game_rerun.json")
    with open(path, "w") as f:
        json.dump(finite_json(out), f, indent=1, allow_nan=False)
    print(json.dumps(summary, indent=1, default=str))
    print(f"saved {path} in {total:.0f}s")


if __name__ == "__main__":
    main()
