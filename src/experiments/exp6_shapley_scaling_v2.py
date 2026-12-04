"""Component CPU benchmarks for Figure 3a, including the dedicated sparse and dense sweeps."""
from src.paths import OUTPUT


import os
import json
import time
from datetime import datetime

from src.timing.reference.lazy_coalition import LazyCoalitionCache
from src.core.shapley_decomposed import shapley_all, shapley_from_scratch
from src.scenarios.scenario_20ff import generate_20ff_scenario
from src.scenarios.scenario_scalable import generate_scenario, scenario_stats

DATA_DIR = OUTPUT / "exp6_shapley_scaling_v2"
THREADS = 1
SEED = 42

# Grids (kept modest so the whole experiment runs in a few minutes).
NAIVE_NS = list(range(8, 21))
SPARSE_NS = [10, 20, 40, 80, 160, 240, 320]
SPARSE_MAX_LANE = 10
DENSE_EXACT_NS = [12, 18, 24, 30, 36]      # exact 2^L still feasible
DENSE_MC_NS = [42, 48]                       # exact infeasible; MC only
DENSE_NS = DENSE_EXACT_NS + DENSE_MC_NS      # MC timed across the full grid
DENSE_MC_SAMPLES = 4000


def _decomposed_time(forwarders, n, l_max, mc_samples, precompute):
    v = LazyCoalitionCache(forwarders, threads=THREADS, solver="ffd")
    t0 = time.process_time()
    if precompute:
        v.precompute_all()
    t_pre = time.process_time() - t0
    t0 = time.process_time()
    phi, info = shapley_all(range(n), v, l_max=l_max, mc_samples=mc_samples,
                            seed=1)
    t_sh = time.process_time() - t0
    vN = v[frozenset(range(n))]
    eff_gap = abs(sum(phi.values()) - vN)
    return phi, info, t_pre, t_sh, vN, eff_gap


def main():
    print("Experiment 6 (v2): Shapley scalability via per-lane decomposition\n")
    results = {"experiment": "exp6_shapley_scaling",
               "timestamp": datetime.now().isoformat(), "seed": SEED}

    # -- Panel 1: naive vs decomposed (exact) on 20ff --
    print("Naive (global 2^n) vs decomposed (per-lane), 20ff scenario:")
    print(f"{'n':>4} | {'naive(s)':>10} | {'decomp(s)':>10} | "
          f"{'speedup':>8} | {'max|gap|':>10}")
    print("-" * 56)
    naive_rows = []
    fwd20 = generate_20ff_scenario(seed=SEED)
    for n in NAIVE_NS:
        v = LazyCoalitionCache(fwd20, threads=THREADS, solver="ffd")
        v.precompute_all()
        t0 = time.process_time()
        naive = {i: shapley_from_scratch(i, set(range(n)), v)[0]
                 for i in range(n)}
        t_naive = time.process_time() - t0
        t0 = time.process_time()
        dec, _ = shapley_all(range(n), v, l_max=99)
        t_dec = time.process_time() - t0
        gap = max(abs(naive[i] - dec[i]) for i in range(n))
        naive_rows.append({"n": n, "naive_s": t_naive, "decomp_s": t_dec,
                           "speedup": t_naive / max(t_dec, 1e-9), "gap": gap})
        print(f"{n:>4} | {t_naive:>10.4f} | {t_dec:>10.4f} | "
              f"{t_naive / max(t_dec, 1e-9):>7.1f}x | {gap:>10.2e}")
    results["naive_vs_decomposed"] = naive_rows

    # -- Panel 2: sparse sweep (L bounded -> ~linear in n) --
    print(f"\nSparse sweep (max_lane={SPARSE_MAX_LANE}, exact):")
    print(f"{'n':>4} | {'lanes':>5} | {'L':>3} | {'precmp(s)':>10} | "
          f"{'shapley(s)':>11} | {'effgap':>9}")
    print("-" * 60)
    sparse_rows = []
    for n in SPARSE_NS:
        fwd = generate_scenario(n, seed=SEED, mode="sparse",
                                max_lane=SPARSE_MAX_LANE)
        st = scenario_stats(fwd)
        _, info, t_pre, t_sh, vN, eff = _decomposed_time(
            fwd, n, l_max=99, mc_samples=0, precompute=True)
        sparse_rows.append({"n": n, "n_lanes": st["n_lanes"],
                            "max_lane": st["max_lane"], "precompute_s": t_pre,
                            "shapley_s": t_sh, "v_N": vN, "eff_gap": eff})
        print(f"{n:>4} | {st['n_lanes']:>5} | {st['max_lane']:>3} | "
              f"{t_pre:>10.3f} | {t_sh:>11.4f} | {eff:>9.1e}")
    results["sparse"] = sparse_rows

    # -- Panel 3: dense sweep (L grows -> exact 2^L wall). Monte-Carlo (pure,
    #    every lane sampled) is timed at *every* n, so the MC curve overlaps the
    #    exact curve over the whole feasible range and the two costs are directly
    #    comparable; MC then continues past the exact wall (n >= 42). --
    print("\nDense sweep (hub lanes fatten; exact 2^L vs Monte-Carlo, full range):")
    print(f"{'n':>4} | {'L':>3} | {'mode':>6} | {'shapley(s)':>11} | "
          f"{'mc_relerr':>10}")
    print("-" * 50)
    dense_rows = []
    for n in DENSE_NS:
        fwd = generate_scenario(n, seed=SEED, mode="dense")
        L = scenario_stats(fwd)["max_lane"]
        # Monte-Carlo time (l_max=0 -> all lanes sampled), measured at every n.
        v = LazyCoalitionCache(fwd, threads=THREADS, solver="ffd")
        t0 = time.process_time()
        mc_phi, _ = shapley_all(range(n), v, l_max=0,
                                mc_samples=DENSE_MC_SAMPLES, seed=1)
        t_mc = time.process_time() - t0
        relerr = None
        if n in DENSE_EXACT_NS:                      # exact 2^L still feasible
            ex_phi, _, _, t_ex, _, _ = _decomposed_time(
                fwd, n, l_max=99, mc_samples=0, precompute=False)
            denom = max(abs(x) for x in ex_phi.values())
            relerr = max(abs(ex_phi[i] - mc_phi[i]) for i in range(n)) / denom
            dense_rows.append({"n": n, "max_lane": L, "mode": "exact",
                               "shapley_s": t_ex, "mc_relerr": relerr})
            print(f"{n:>4} | {L:>3} | {'exact':>6} | {t_ex:>11.4f} | "
                  f"{relerr:>10.2%}")
        dense_rows.append({"n": n, "max_lane": L, "mode": "mc",
                           "shapley_s": t_mc, "mc_relerr": relerr})
        tag = f"{relerr:.2%}" if relerr is not None else "(exact 2^%d)" % L
        print(f"{n:>4} | {L:>3} | {'mc':>6} | {t_mc:>11.4f} | {tag:>10}")
    results["dense"] = dense_rows

    # -- Save --
    os.makedirs(DATA_DIR, exist_ok=True)
    outpath = os.path.join(DATA_DIR, "results.json")
    with open(outpath, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {outpath}")


if __name__ == "__main__":
    main()
