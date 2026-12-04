"""Arrival-order sensitivity of final charges on the fixed realistic market."""
from src.paths import OUTPUT


import os
import sys
import time
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict

from src.core.lazy_coalition import LazyCoalitionCache
from src.core.separation_dp import make_dp_separator
from src.core.shapley_decomposed import ShapleyDecomposer
from src.core.subsidy_solver_v2 import solve_subsidy_lexicographic_v2
from src.scenarios.scenario_flexible import gen_realistic

DATA_DIR = OUTPUT / "exp3_v3"

THREADS = os.cpu_count() or 1
PARITY_MAX_N = 18          # global-enumeration parity only feasible up to here
L_MAX = 99                 # exact per-lane Shapley (sparse keeps lane size <= ~10)

# Exact lane-factor DP separation: the realistic
# structure is sparse (bounded lane size), so 2^tw bucket elimination replaces
# the parallel 2^n coalition scan -- validated identical E*/subsidies, far faster,
# and the path past n=30. Set env DSFAP_SEP=scan to force the legacy parallel scan.
USE_SCAN = os.environ.get("DSFAP_SEP", "dp").lower() == "scan"


def _n_random(n: int) -> int:
    """Fewer random orders as n grows (the separation scan is 2^n)."""
    if n <= 20:
        return 20
    if n <= 26:
        return 10
    return 5


# -- One DSFAP trajectory for a given arrival order --------------------------

def run_dsfap(forwarders, arrival_order, roles, v, n_jobs):
    """Run DSFAP with the given arrival order. Returns (steps, timing)."""
    decomposer = ShapleyDecomposer(v, l_max=L_MAX)
    dp_sep = None if USE_SCAN else make_dp_separator()
    prev_alloc = None
    steps = []
    sep_wall = sep_cpu = 0.0
    used_mc = False

    for t, new_agent in enumerate(arrival_order):
        current_agents = frozenset(arrival_order[:t + 1])
        agent_list = list(arrival_order[:t + 1])

        # -- Shapley update (only the new agent's lanes recompute) --
        shapley_t = decomposer.add_agent(new_agent)
        if decomposer.mc_lanes:
            used_mc = True

        # -- Subsidy: lazy CG with exact DP separation (scan if forced) --
        subsidies, st = solve_subsidy_lexicographic_v2(
            agent_list, shapley_t, v, prev_alloc, mode="lazy",
            n_jobs=(n_jobs if USE_SCAN else 1),
            forwarders=(forwarders if USE_SCAN else None),
            worker_precompute=False, separator=dp_sep)
        sep_wall += st["separation_time"]
        sep_cpu += st["separation_cpu_time"]

        alloc = {a: shapley_t[a] - subsidies[a] for a in agent_list}
        v_Nt = v[current_agents]
        total_sub = sum(subsidies.values())
        sub_pct = total_sub / v_Nt * 100 if v_Nt > 0 else 0.0

        steps.append({
            "t": t + 1,
            "new_agent": new_agent,
            "new_role": roles[new_agent],
            "v_Nt": v_Nt,
            "total_subsidy": total_sub,
            "subsidy_pct": sub_pct,
            "shapley": dict(shapley_t),
            "subsidies": dict(subsidies),
            "allocations": dict(alloc),
            "n_cg_iterations": st["n_cg_iterations"],
            "n_constraints_generated": st["n_constraints_generated"],
            "separation_wall_s": st["separation_time"],
            "separation_cpu_s": st["separation_cpu_time"],
        })
        prev_alloc = dict(alloc)

    return steps, {"separation_wall_s": sep_wall, "separation_cpu_s": sep_cpu,
                   "used_mc": used_mc}


# -- Parity guard (small n only) ---------------------------------------------

def check_shapley_parity(forwarders, v, n):
    """Assert decomposed Shapley == global enumeration at the final step."""
    from src.core.shapley_decomposed import shapley_from_scratch
    order = list(range(n))
    dec = ShapleyDecomposer(v, l_max=L_MAX)
    for j in order:
        shap = dec.add_agent(j)
    agents = frozenset(order)
    ref = {a: shapley_from_scratch(a, agents, v)[0] for a in order}
    gap = max(abs(ref[a] - shap[a]) for a in order)
    assert gap < 1e-6, f"Shapley parity broken: gap={gap}"
    print(f"  Shapley parity (decomposed vs global) at n={n}: gap={gap:.2e}  OK")


# -- Main --------------------------------------------------------------------

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    n_random = int(sys.argv[2]) if len(sys.argv) > 2 else _n_random(n)
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    n_jobs = THREADS

    t_total_start = time.time()
    print(f"Experiment 3 (v3): Arrival-Order Sensitivity (n={n})")
    print(f"Scenario: realistic 3L/7M/10S, sparse lanes; seed {seed}")
    print(f"CPU cores: {THREADS}, n_jobs={n_jobs}, random orders={n_random}\n")

    forwarders, roles = gen_realistic(n=n, seed=seed)
    v = LazyCoalitionCache(forwarders, threads=THREADS, solver="ffd")
    v.precompute_all()
    print(f"Coalition cache: {v.num_computed} per-TL entries precomputed "
          f"(max lane = {max(len(v.lane_agents(tl)) for tl in v.lanes)})")

    if n <= PARITY_MAX_N:
        check_shapley_parity(forwarders, v, n)
    print()

    all_results = {}

    def role_order(order_roles):
        return ([i for i in range(n) if roles[i] == order_roles[0]] +
                [i for i in range(n) if roles[i] == order_roles[1]] +
                [i for i in range(n) if roles[i] == order_roles[2]])

    # -- Large-first / Small-first --
    for key, seq in (("large_first", ("Large", "Mid", "Small")),
                     ("small_first", ("Small", "Mid", "Large"))):
        order = role_order(seq)
        t0 = time.time()
        steps, tm = run_dsfap(forwarders, order, roles, v, n_jobs)
        elapsed = time.time() - t0
        all_results[key] = {
            "order": order,
            "steps": steps,
            "final_subsidy": steps[-1]["total_subsidy"],
            "final_subsidy_pct": steps[-1]["subsidy_pct"],
            "wall_s": elapsed,
            "separation_wall_s": tm["separation_wall_s"],
            "separation_cpu_s": tm["separation_cpu_s"],
        }
        print(f"{key:>12}: sub={steps[-1]['total_subsidy']:>12,.1f} "
              f"({steps[-1]['subsidy_pct']:>5.2f}%)  wall={elapsed:.1f}s  "
              f"sepCPU={tm['separation_cpu_s']:.1f}s")

    # -- Random orders --
    import random
    rng = random.Random(123)
    random_trials = []
    print(f"\nRandom orders ({n_random}):")
    for trial in range(n_random):
        perm = list(range(n))
        rng.shuffle(perm)
        t0 = time.time()
        steps, tm = run_dsfap(forwarders, perm, roles, v, n_jobs)
        elapsed = time.time() - t0
        random_trials.append({
            "order": perm,
            "steps": steps,
            "final_subsidy": steps[-1]["total_subsidy"],
            "final_subsidy_pct": steps[-1]["subsidy_pct"],
            "wall_s": elapsed,
            "separation_wall_s": tm["separation_wall_s"],
            "separation_cpu_s": tm["separation_cpu_s"],
        })
        print(f"  trial {trial+1:>2}: sub={steps[-1]['total_subsidy']:>12,.1f} "
              f"({steps[-1]['subsidy_pct']:>5.2f}%)  wall={elapsed:.1f}s")

    subs = [r["final_subsidy"] for r in random_trials]
    pcts = [r["final_subsidy_pct"] for r in random_trials]
    if random_trials:
        mean_sub = sum(subs) / len(subs)
        std_sub = (sum((s - mean_sub) ** 2 for s in subs) / len(subs)) ** 0.5
        all_results["random"] = {
            "n_trials": n_random,
            "mean_subsidy": mean_sub,
            "std_subsidy": std_sub,
            "min_subsidy": min(subs),
            "max_subsidy": max(subs),
            "mean_subsidy_pct": sum(pcts) / len(pcts),
            "trials": random_trials,
        }
    else:
        all_results["random"] = {"n_trials": 0, "trials": []}

    all_finals = [all_results["large_first"]["final_subsidy"],
                  all_results["small_first"]["final_subsidy"]] + subs
    best, worst = min(all_finals), max(all_finals)
    price = worst / best if best > 0 else float("inf")
    print(f"\nPrice of ordering: {price:.2f}x  (worst/best = {worst:,.1f}/{best:,.1f})")

    total_elapsed = time.time() - t_total_start
    total_sep_wall = sum(all_results[k]["separation_wall_s"]
                         for k in ("large_first", "small_first")) + \
        sum(r["separation_wall_s"] for r in random_trials)
    total_sep_cpu = sum(all_results[k]["separation_cpu_s"]
                        for k in ("large_first", "small_first")) + \
        sum(r["separation_cpu_s"] for r in random_trials)
    print(f"\nTotal wall: {total_elapsed:.1f}s | separation wall: "
          f"{total_sep_wall:.1f}s | separation CPU (all workers): "
          f"{total_sep_cpu:.1f}s")

    # -- Save --
    os.makedirs(DATA_DIR, exist_ok=True)
    outpath = os.path.join(DATA_DIR, "results.json")
    with open(outpath, "w") as f:
        json.dump({
            "experiment": "exp3_arrival_order_v3",
            "timestamp": datetime.now().isoformat(),
            "n_forwarders": n,
            "n_random": n_random,
            "seed": seed,
            "scenario": "flexible_realistic_15lane_hub_niche",
            "roles": {str(i): roles[i] for i in range(n)},
            "cpu_cores": THREADS,
            "n_jobs": n_jobs,
            "timing": {
                "total_wall_s": total_elapsed,
                "separation_wall_s": total_sep_wall,
                "separation_cpu_s": total_sep_cpu,
            },
            "results": all_results,
        }, f, indent=2, default=str)
    print(f"Results saved to {outpath}")


if __name__ == "__main__":
    main()
