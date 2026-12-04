"""Unconditioned market-structure subsidy and savings study (Figure 2)."""
from src.paths import OUTPUT


import os
import sys
import time
import json
from datetime import datetime
from multiprocessing import Pool
from typing import Dict

from src.core.lazy_coalition import LazyCoalitionCache
from src.core.separation_dp import make_dp_separator
from src.core.shapley_decomposed import ShapleyDecomposer
from src.core.subsidy_solver_v2 import solve_subsidy_lexicographic_v2
from src.scenarios.scenario_flexible import STRUCTURES

DATA_DIR = OUTPUT / "exp2_v3"

THREADS = os.cpu_count() or 1
# Monte-Carlo fallback parameters for the dense (homogeneous) lanes.
DENSE_L_MAX = 16
DENSE_MC_SAMPLES = 4000
SPARSE_L_MAX = 99      # exact (sparse keeps lane size <= ~10)

# Exact lane-factor DP separation replaces the parallel
# 2^n coalition scan with a 2^tw bucket elimination on the SPARSE structures --
# validated identical E*/subsidies, far faster, and the path past n=30. The dense
# (homogeneous) structure keeps the parallel scan: its 2^L hub-factor build is the
# same wall and the DP gains little there. Set env DSFAP_SEP=scan to force the
# legacy parallel scan everywhere (parity / reproducing earlier runs).
USE_SCAN = os.environ.get("DSFAP_SEP", "dp").lower() == "scan"


def _n_seeds(n: int) -> int:
    if n <= 20:
        return 10
    if n <= 26:
        return 3
    return 1


def _mean(xs):
    return sum(xs) / len(xs)


def _std(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


# 95% two-sided Student-t critical values, keyed by degrees of freedom (matches
# exp2_subsidies_v2 so the v3 tables/abstract can report mean +/- 95% CI).
_T95_DF = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
           7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def _ci95(xs):
    """Half-width of the 95% Student-t confidence interval on the mean."""
    n = len(xs)
    if n < 2:
        return 0.0
    tcrit = _T95_DF.get(n - 1, 1.96)
    return tcrit * _std(xs) / (n ** 0.5)


# -- One structure, one seed -------------------------------------------------

def run_structure(name, label, gen_func, is_dense, n, seed, n_jobs):
    forwarders, roles = gen_func(n=n, seed=seed)
    arrival_order = list(range(n))

    v = LazyCoalitionCache(forwarders, threads=THREADS, solver="ffd")
    if not is_dense:
        v.precompute_all()  # sparse: bounded sum 2^|F_l|; speeds lookups
    max_lane = max(len(v.lane_agents(tl)) for tl in v.lanes)

    if is_dense:
        decomposer = ShapleyDecomposer(v, l_max=DENSE_L_MAX,
                                       mc_samples=DENSE_MC_SAMPLES, seed=seed)
    else:
        decomposer = ShapleyDecomposer(v, l_max=SPARSE_L_MAX)

    # Exact lane-factor DP separation for every structure (numpy-vectorized, so
    # the dense 2^tw hub elimination is fast too); parallel scan only when forced.
    use_dp = not USE_SCAN
    dp_sep = make_dp_separator() if use_dp else None

    prev_alloc = None
    steps = []
    sep_wall = sep_cpu = 0.0
    t0 = time.time()

    for t, new_agent in enumerate(arrival_order):
        current_agents = frozenset(arrival_order[:t + 1])
        agent_list = list(arrival_order[:t + 1])

        shapley_t = decomposer.add_agent(new_agent)

        subsidies, st = solve_subsidy_lexicographic_v2(
            agent_list, shapley_t, v, prev_alloc, mode="lazy",
            n_jobs=(1 if use_dp else n_jobs),
            forwarders=(None if use_dp else forwarders),
            worker_precompute=False, separator=dp_sep)
        sep_wall += st["separation_time"]
        sep_cpu += st["separation_cpu_time"]

        alloc = {a: shapley_t[a] - subsidies[a] for a in agent_list}
        v_Nt = v[current_agents]
        total_sub = sum(subsidies.values())
        standalone_sum = sum(v[frozenset({a})] for a in agent_list)
        sub_pct = total_sub / v_Nt * 100 if v_Nt > 0 else 0.0
        saving_pct = ((standalone_sum - v_Nt) / standalone_sum * 100
                      if standalone_sum > 0 else 0.0)

        steps.append({
            "t": t + 1,
            "subsidy_pct": sub_pct,
            "saving_pct": saving_pct,
            "total_subsidy": total_sub,
            "v_Nt": v_Nt,
            "separation_wall_s": st["separation_time"],
            "separation_cpu_s": st["separation_cpu_time"],
            "n_cg_iterations": st["n_cg_iterations"],
        })
        prev_alloc = dict(alloc)

    elapsed = time.time() - t0
    used_mc = bool(decomposer.mc_lanes)
    print(f"  [{name}] seed {seed}: sub%={steps[-1]['subsidy_pct']:.2f} "
          f"sav%={steps[-1]['saving_pct']:.1f} L={max_lane} "
          f"mc={used_mc} sep={'dp' if use_dp else 'scan'} "
          f"wall={elapsed:.1f}s sepCPU={sep_cpu:.1f}s")

    return {
        "seed": seed,
        "final_subsidy_pct": steps[-1]["subsidy_pct"],
        "final_saving_pct": steps[-1]["saving_pct"],
        "subsidy_pct_trajectory": [s["subsidy_pct"] for s in steps],
        "max_lane": max_lane,
        "used_mc": used_mc,
        "wall_s": elapsed,
        "separation_wall_s": sep_wall,
        "separation_cpu_s": sep_cpu,
        "steps": steps,
    }


# -- Main --------------------------------------------------------------------

def _run_task(args):
    """Pool worker: one (structure, seed) cell, single-core (DP separation)."""
    name, label, gen_func, is_dense, n, seed = args
    return name, run_structure(name, label, gen_func, is_dense, n, seed, 1)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else _n_seeds(n)
    seeds = list(range(42, 42 + n_seeds))
    n_jobs = THREADS

    t_total_start = time.time()
    print(f"Experiment 2 (v3): Subsidy Levels Across Market Structures (n={n})")
    print(f"Seeds: {seeds}, CPU cores: {THREADS}, n_jobs={n_jobs}\n")

    # DP separation is single-core, so run every (structure, seed) cell
    # concurrently instead of spending all cores on one scan at a time. pool.map
    # preserves task order => per_structure[name] stays seed-ordered. The legacy
    # scan path (DSFAP_SEP=scan) stays serial (it uses all cores per solve).
    parallel = (not USE_SCAN) and os.environ.get("EXP2_PARALLEL", "1") != "0"
    per_structure = {name: [] for name in STRUCTURES}
    if parallel:
        tasks = [(name, label, gen_func, is_dense, n, seed)
                 for seed in seeds
                 for name, (label, gen_func, is_dense) in STRUCTURES.items()]
        print(f"Parallel: {len(tasks)} (structure, seed) cells over "
              f"{min(len(tasks), THREADS)} workers (DP, 1 core each)\n")
        with Pool(processes=min(len(tasks), THREADS)) as pool:
            for name, rec in pool.map(_run_task, tasks):
                per_structure[name].append(rec)
    else:
        for seed in seeds:
            print(f"Seed {seed}:")
            for name, (label, gen_func, is_dense) in STRUCTURES.items():
                per_structure[name].append(
                    run_structure(name, label, gen_func, is_dense, n, seed, n_jobs))

    # -- Aggregate --
    aggregates = {}
    any_mc = {}
    for name in STRUCTURES:
        recs = per_structure[name]
        subs = [r["final_subsidy_pct"] for r in recs]
        savs = [r["final_saving_pct"] for r in recs]
        # Per-step trajectory aggregation (mean +/- std/CI bands for fig_subsidies).
        n_steps = len(recs[0]["subsidy_pct_trajectory"])
        traj_mean, traj_std, traj_ci95 = [], [], []
        for t in range(n_steps):
            pcts = [r["subsidy_pct_trajectory"][t] for r in recs]
            traj_mean.append(_mean(pcts))
            traj_std.append(_std(pcts))
            traj_ci95.append(_ci95(pcts))
        aggregates[name] = {
            "label": STRUCTURES[name][0],
            "final_subsidy_pct_mean": _mean(subs),
            "final_subsidy_pct_std": _std(subs),
            "final_subsidy_pct_ci95": _ci95(subs),
            "final_saving_pct_mean": _mean(savs),
            "final_saving_pct_std": _std(savs),
            "final_saving_pct_ci95": _ci95(savs),
            "subsidy_pct_trajectory_mean": traj_mean,
            "subsidy_pct_trajectory_std": traj_std,
            "subsidy_pct_trajectory_ci95": traj_ci95,
            "max_lane": recs[0]["max_lane"],
            "used_mc": any(r["used_mc"] for r in recs),
        }
        any_mc[name] = aggregates[name]["used_mc"]

    print(f"\n{'='*78}\nAGGREGATE ({n_seeds} seed(s), mean +/- std)\n{'='*78}")
    print(f"  {'Structure':>22} | {'Sub% mean':>10} | {'Sub% std':>9} | "
          f"{'Sav% mean':>10} | {'L':>3} | MC")
    for name in STRUCTURES:
        a = aggregates[name]
        print(f"  {a['label']:>22} | {a['final_subsidy_pct_mean']:>10.2f} | "
              f"{a['final_subsidy_pct_std']:>9.2f} | "
              f"{a['final_saving_pct_mean']:>10.1f} | {a['max_lane']:>3} | "
              f"{'yes' if a['used_mc'] else 'no'}")
    if any(any_mc.values()):
        print("\n  NOTE: 'MC=yes' structures used Monte-Carlo Shapley on dense "
              "lanes (approximate, ~0.5-1% per SCALABILITY_NOTES sec 3.1).")

    total_elapsed = time.time() - t_total_start
    total_sep_cpu = sum(r["separation_cpu_s"]
                        for recs in per_structure.values() for r in recs)
    print(f"\nTotal wall: {total_elapsed:.1f}s | separation CPU (all workers): "
          f"{total_sep_cpu:.1f}s")

    # -- Save --
    os.makedirs(DATA_DIR, exist_ok=True)
    outpath = os.path.join(DATA_DIR, "results.json")
    with open(outpath, "w") as f:
        json.dump({
            "experiment": "exp2_subsidies_v3",
            "timestamp": datetime.now().isoformat(),
            "n_forwarders": n,
            "n_seeds": n_seeds,
            "seeds": seeds,
            "cpu_cores": THREADS,
            "n_jobs": n_jobs,
            "timing": {"total_wall_s": total_elapsed,
                       "separation_cpu_s": total_sep_cpu},
            "aggregates": aggregates,
            "per_structure": per_structure,
        }, f, indent=2, default=str)
    print(f"Results saved to {outpath}")


if __name__ == "__main__":
    main()
