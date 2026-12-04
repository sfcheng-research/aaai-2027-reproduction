"""Timing comparison of incremental and from-scratch Shapley aggregation at n=20."""
from src.paths import OUTPUT


import os
import copy
import json
import math
import time
import itertools
from typing import Dict, FrozenSet, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from src.timing.reference.lazy_coalition import LazyCoalitionCache
from src.core.cplex_env import import_cplex
from src.scenarios.scenario_20ff import generate_20ff_scenario

DATA_DIR = OUTPUT / "exp1_caching_v2"

N = 20
N_SEEDS = 5
SEEDS = list(range(42, 42 + N_SEEDS))

THREADS = os.cpu_count() or 1

# Adaptive repeats: same constants as exp1_caching (target ~3s per step).
TIME_BUDGET_S = 3.0
MAX_REPEATS = 50
MIN_REPEATS_FLOOR = 3


# -- Shapley: cached (incremental Z-values) -------------------------
# (formerly imported from exp1_caching.py, now archived)

@dataclass
class ShapleyCache:
    Z_values: Dict[int, Dict[int, float]] = field(default_factory=dict)
    agents: FrozenSet[int] = field(default_factory=frozenset)


def shapley_initial(agent: int, v) -> Tuple[float, Dict[int, float]]:
    Z = {0: v[frozenset({agent})]}
    return v[frozenset({agent})], Z


def shapley_from_scratch(
    agent: int, agents: FrozenSet[int], v,
) -> Tuple[float, Dict[int, float]]:
    n = len(agents)
    others = agents - {agent}
    Z = {}
    for k in range(n):
        z_val = 0.0
        for C in itertools.combinations(sorted(others), k):
            C_set = frozenset(C)
            z_val += v[C_set | {agent}] - v[C_set]
        Z[k] = z_val
    phi = sum(
        math.factorial(k) * math.factorial(n - 1 - k) / math.factorial(n) * Z[k]
        for k in range(n)
    )
    return phi, Z


def shapley_incremental(
    agent_i: int, new_agent_j: int,
    old_agents: FrozenSet[int], old_Z: Dict[int, float], v,
) -> Tuple[float, Dict[int, float]]:
    N_prime = old_agents | {new_agent_j}
    n_new = len(N_prime)
    n_old = len(old_agents)
    others_old = old_agents - {agent_i}

    new_Z = {0: old_Z[0]}
    for k in range(1, n_old + 1):
        delta = 0.0
        for C in itertools.combinations(sorted(others_old), k - 1):
            C_set = frozenset(C)
            delta += v[C_set | {new_agent_j, agent_i}] - v[C_set | {new_agent_j}]
        new_Z[k] = old_Z.get(k, 0.0) + delta

    phi = sum(
        math.factorial(k) * math.factorial(n_new - 1 - k) / math.factorial(n_new) * new_Z[k]
        for k in range(n_new)
    )
    return phi, new_Z


# -- Shapley: from-scratch (no Z-value caching) ---------------------

def shapley_all_from_scratch(
    agents: FrozenSet[int], v,
) -> Dict[int, float]:
    """Compute Shapley for all agents from scratch (no caching)."""
    result = {}
    for agent in agents:
        phi, _ = shapley_from_scratch(agent, agents, v)
        result[agent] = phi
    return result


# -- QP subsidy ------------------------------------------------------

def solve_subsidy_qp(
    agents: List[int],
    shapley: Dict[int, float],
    v,
    prev_allocation: Optional[Dict[int, float]] = None,
) -> Dict[int, float]:
    cplex = import_cplex()

    n = len(agents)
    agent_list = sorted(agents)
    agent_idx = {a: i for i, a in enumerate(agent_list)}

    prob = cplex.Cplex()
    prob.set_log_stream(None)
    prob.set_error_stream(None)
    prob.set_warning_stream(None)
    prob.set_results_stream(None)

    var_names = [f"e_{i}" for i in range(n)]
    prob.variables.add(names=var_names, lb=[0.0] * n, ub=[cplex.infinity] * n)
    prob.objective.set_sense(prob.objective.sense.minimize)
    prob.objective.set_quadratic_coefficients([(i, i, 2.0) for i in range(n)])

    rows, rhs, names = [], [], []
    for size in range(1, n):
        for combo in itertools.combinations(agent_list, size):
            C = frozenset(combo)
            phi_sum = sum(shapley[a] for a in combo)
            indices = [agent_idx[a] for a in combo]
            rows.append(cplex.SparsePair(ind=indices, val=[1.0] * len(indices)))
            rhs.append(phi_sum - v[C])
            names.append(f"core_{'_'.join(str(a) for a in combo)}")

    if prev_allocation is not None:
        for a in agent_list:
            if a in prev_allocation:
                rows.append(cplex.SparsePair(ind=[agent_idx[a]], val=[1.0]))
                rhs.append(shapley[a] - prev_allocation[a])
                names.append(f"consist_{a}")

    if rows:
        prob.linear_constraints.add(
            lin_expr=rows, senses=["G"] * len(rows), rhs=rhs, names=names,
        )

    prob.solve()
    if prob.solution.get_status() not in (1, 6, 101, 102):
        raise RuntimeError(f"CPLEX QP failed: {prob.solution.get_status_string()}")
    sol = prob.solution.get_values()
    return {a: max(0.0, sol[agent_idx[a]]) for a in agent_list}


# -- Timing-step wrappers --------------------------------------------

def _time_cached_step(t, arrival_order, cache_Z, new_agent, current_agents, v):
    """Run one cached Shapley step, return (shapley_dict, updated_Z, elapsed_s)."""
    shapley_t = {}
    t0 = time.perf_counter()
    if t == 0:
        phi, Z = shapley_initial(new_agent, v)
        shapley_t[new_agent] = phi
        cache_Z[new_agent] = Z
    else:
        old_agents = frozenset(arrival_order[:t])
        for agent_i in arrival_order[:t]:
            phi, new_Z = shapley_incremental(
                agent_i, new_agent, old_agents, cache_Z[agent_i], v
            )
            shapley_t[agent_i] = phi
            cache_Z[agent_i] = new_Z
        _, Z_new = shapley_from_scratch(new_agent, current_agents, v)
        shapley_t[new_agent] = v[current_agents] - sum(shapley_t[a] for a in old_agents)
        cache_Z[new_agent] = Z_new
    elapsed = time.perf_counter() - t0
    return shapley_t, cache_Z, elapsed


def _time_nocache_step(current_agents, v):
    """Run one from-scratch Shapley step, return (shapley_dict, elapsed_s)."""
    t0 = time.perf_counter()
    shapley_t = shapley_all_from_scratch(current_agents, v)
    elapsed = time.perf_counter() - t0
    return shapley_t, elapsed


# -- Single-seed run -------------------------------------------------

def run_single_seed(seed):
    """Run the cached-vs-nocache timing loop for one scenario seed.

    Adapted from exp1_caching.run_experiment: that driver prints and writes
    its own results.json but does not return per-step data, so the timing
    loop is replicated here with the same constants and imported helpers.
    """
    forwarders = generate_20ff_scenario(seed=seed)
    n = len(forwarders)
    arrival_order = list(range(n))

    v = LazyCoalitionCache(forwarders, threads=THREADS, solver="ffd")
    v.precompute_all()
    print(f"  Per-TL cache: {v.num_computed} entries precomputed")

    cache = ShapleyCache()
    prev_alloc = None
    steps = []
    est_step_time = 0.0001  # initial estimate

    print(f"  {'Step':>6} | {'n':>3} | {'Cached(ms)':>12} | {'NoCach(ms)':>12} | "
          f"{'Speedup':>8} | {'Repeats':>7}")
    print("  " + "-" * 68)

    for t, new_agent in enumerate(arrival_order):
        current_agents = frozenset(arrival_order[:t + 1])
        agent_list = list(arrival_order[:t + 1])

        repeats = max(MIN_REPEATS_FLOOR,
                      min(MAX_REPEATS,
                          int(TIME_BUDGET_S / (2 * est_step_time + 1e-9))))

        # -- Averaged timing --
        saved_Z = copy.deepcopy(cache.Z_values)
        cached_times, nocache_times = [], []
        for _ in range(repeats):
            cache.Z_values = copy.deepcopy(saved_Z)
            _, _, t_c = _time_cached_step(
                t, arrival_order, cache.Z_values, new_agent, current_agents, v)
            cached_times.append(t_c)

            _, t_nc = _time_nocache_step(current_agents, v)
            nocache_times.append(t_nc)

        t_cached = sum(cached_times) / len(cached_times)
        t_nocache = sum(nocache_times) / len(nocache_times)

        # Commit the actual step
        cache.Z_values = copy.deepcopy(saved_Z)
        shapley_cached, cache.Z_values, _ = _time_cached_step(
            t, arrival_order, cache.Z_values, new_agent, current_agents, v)

        # Update estimate for next step (~2x growth expected)
        est_step_time = t_cached * 2.5

        # Verify correctness
        shapley_nocache = shapley_all_from_scratch(current_agents, v)
        for a in agent_list:
            if abs(shapley_cached[a] - shapley_nocache[a]) > 1e-4:
                print(f"  WARNING: mismatch at seed={seed}, t={t+1}, agent {a}")

        # QP for allocation (maintains prev_alloc for consistency)
        subsidies = solve_subsidy_qp(agent_list, shapley_cached, v, prev_alloc)
        alloc = {a: shapley_cached[a] - subsidies[a] for a in agent_list}
        prev_alloc = dict(alloc)

        speedup = t_nocache / t_cached if t_cached > 1e-12 else float("inf")
        steps.append({
            "t": t + 1,
            "n_agents": t + 1,
            "shapley_cached_ms": t_cached * 1000,
            "shapley_nocache_ms": t_nocache * 1000,
            "speedup": speedup,
            "repeats": repeats,
        })
        print(f"    t={t+1:>2} | {t+1:>3} | {t_cached*1000:>12.4f} | "
              f"{t_nocache*1000:>12.4f} | {speedup:>7.2f}x | {repeats:>7}")

    total_cached = sum(s["shapley_cached_ms"] for s in steps)
    total_nocache = sum(s["shapley_nocache_ms"] for s in steps)
    savings_pct = ((total_nocache - total_cached) / total_nocache * 100
                   if total_nocache > 0 else 0.0)
    print(f"  Seed {seed}: total cached {total_cached:,.1f} ms, "
          f"nocache {total_nocache:,.1f} ms, savings {savings_pct:.1f}%")

    return {
        "seed": seed,
        "steps": steps,
        "totals": {
            "shapley_cached_ms": total_cached,
            "shapley_nocache_ms": total_nocache,
            "overall_speedup": (total_nocache / total_cached
                                if total_cached > 0 else float("inf")),
            "savings_pct": savings_pct,
        },
    }


# -- Aggregation helpers ---------------------------------------------

def _mean(xs):
    return sum(xs) / len(xs)


def _std(xs):
    """Sample standard deviation (Bessel-corrected, /(n-1))."""
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5


# 95% two-sided Student-t critical values, keyed by degrees of freedom.
_T95_DF = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
           7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def _ci95(xs):
    """Half-width of the 95% Student-t confidence interval on the mean."""
    n = len(xs)
    if n < 2:
        return 0.0
    tcrit = _T95_DF.get(n - 1, 1.96)
    return tcrit * _std(xs) / (n ** 0.5)


# -- Main ------------------------------------------------------------

def main():
    t_total_start = time.time()
    print(f"Experiment 1 (v2): Multi-Seed Caching Speedup (n=1..{N})")
    print(f"Seeds: {SEEDS}, CPU cores: {THREADS}\n")

    per_seed = []
    for seed in SEEDS:
        print(f"\n{'=' * 70}")
        print(f"SEED {seed}")
        print(f"{'=' * 70}")
        per_seed.append(run_single_seed(seed))

    # -- Aggregate per step across seeds --
    agg_steps = []
    for t in range(N):
        cached = [r["steps"][t]["shapley_cached_ms"] for r in per_seed]
        nocache = [r["steps"][t]["shapley_nocache_ms"] for r in per_seed]
        speedups = [r["steps"][t]["speedup"] for r in per_seed]
        agg_steps.append({
            "t": t + 1,
            "n_agents": t + 1,
            "cached_ms_mean": _mean(cached),
            "cached_ms_std": _std(cached),
            "cached_ms_ci95": _ci95(cached),
            "nocache_ms_mean": _mean(nocache),
            "nocache_ms_std": _std(nocache),
            "nocache_ms_ci95": _ci95(nocache),
            "speedup_mean": _mean(speedups),
            "speedup_std": _std(speedups),
            "speedup_ci95": _ci95(speedups),
        })

    savings = [r["totals"]["savings_pct"] for r in per_seed]
    overall_speedups = [r["totals"]["overall_speedup"] for r in per_seed]

    # -- Summary --
    print(f"\n{'=' * 70}")
    print(f"AGGREGATE PER-STEP TIMING ({N_SEEDS} seeds, mean ± std)")
    print(f"{'=' * 70}")
    print(f"  {'t':>3} | {'Cached(ms)':>20} | {'NoCach(ms)':>20} | {'Speedup':>14}")
    print(f"  {'-'*3}-+-{'-'*20}-+-{'-'*20}-+-{'-'*14}")
    for s in agg_steps:
        print(f"  {s['t']:>3} | {s['cached_ms_mean']:>11.4f} ± {s['cached_ms_std']:>6.4f} | "
              f"{s['nocache_ms_mean']:>11.4f} ± {s['nocache_ms_std']:>6.4f} | "
              f"{s['speedup_mean']:>6.2f} ± {s['speedup_std']:>4.2f}")

    print(f"\n  Cumulative-time savings per seed: "
          + ", ".join(f"{r['seed']}: {r['totals']['savings_pct']:.1f}%"
                      for r in per_seed))
    print(f"  Aggregate savings: {_mean(savings):.1f} ± {_std(savings):.1f}% "
          f"(95% CI ±{_ci95(savings):.1f})")
    print(f"  Aggregate overall speedup: {_mean(overall_speedups):.2f} "
          f"± {_std(overall_speedups):.2f}x (95% CI ±{_ci95(overall_speedups):.2f})")

    total_elapsed = time.time() - t_total_start
    print(f"\nTotal experiment time: {total_elapsed:.1f}s")

    # -- Save --
    os.makedirs(DATA_DIR, exist_ok=True)
    outpath = os.path.join(DATA_DIR, "results.json")
    with open(outpath, "w") as f:
        json.dump({
            "experiment": "exp1_caching_speedup_multiseed",
            "timestamp": datetime.now().isoformat(),
            "scenario": "20ff_realistic",
            "n_forwarders": N,
            "n_seeds": N_SEEDS,
            "seeds": SEEDS,
            "cpu_cores": THREADS,
            "per_seed": per_seed,
            "aggregate_steps": agg_steps,
            "aggregate_totals": {
                "savings_pct_mean": _mean(savings),
                "savings_pct_std": _std(savings),
                "savings_pct_ci95": _ci95(savings),
                "overall_speedup_mean": _mean(overall_speedups),
                "overall_speedup_std": _std(overall_speedups),
                "overall_speedup_ci95": _ci95(overall_speedups),
            },
        }, f, indent=2, default=str)
    print(f"Results saved to {outpath}")


if __name__ == "__main__":
    main()
