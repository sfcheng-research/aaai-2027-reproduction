"""Matched baseline study with five allocation rules on the same synthetic markets."""
from src.paths import OUTPUT

import json
import math
import os
import sys
import time
import traceback
from datetime import datetime
from multiprocessing import Pool

from src.core.cplex_env import import_cplex
from src.core.lazy_coalition import LazyCoalitionCache
from src.core.separation_dp import (build_lane_factors, min_fill_order,
                                     lane_scopes, separate_violation_dp)
from src.core.shapley_decomposed import ShapleyDecomposer
from src.core.subsidy_solver_v2 import solve_subsidy_lexicographic_v2
from src.scenarios.scenario_flexible import STRUCTURES

DATA_DIR = OUTPUT / "exp4_v3"
# A dense n=30 worker holds ~700 MB (the 2^21 hub-lane cost table), so on a
# many-core host one process per core can exhaust RAM before it exhausts CPU.
# EXP4_WORKERS caps the pool independently of the core count.
THREADS = int(os.environ.get("EXP4_WORKERS") or os.cpu_count() or 1)
DENSE_L_MAX, DENSE_MC = 16, 4000
SPARSE_L_MAX = 99
TOL = 1e-6
# Scale-aware separation acceptance: on v(C) ~ 1e6 an absolute 1e-6 is far
# tighter than CPLEX's scaled feasibility tolerance, causing the exact DP
# separator and CPLEX to disagree on borderline points. Accept when the
# violation is within SEP_ABS_TOL + SEP_REL_TOL*|v(C)|.
SEP_ABS_TOL = 1e-6
SEP_REL_TOL = 1e-6
SOLVER_SEED = 20240517
OK = (1, 6, 101, 102)
MECHS = ["dsfap", "shapley_only", "fairest_core", "static_cos", "online_mc"]


def _silence(p):
    for s in (p.set_log_stream, p.set_error_stream, p.set_warning_stream,
              p.set_results_stream):
        s(None)


def _deterministic(p):
    """Force reproducible, numerically-stable CPLEX solves.

    Under the per-cell multiprocessing Pool, default (opportunistic) parallelism
    makes the ill-conditioned dense-Homogeneous QP non-deterministic run-to-run.
    Single-threaded + deterministic mode + fixed seed + numerical emphasis pins
    the result and reduces the frequency of a broken "optimal" solve."""
    p.parameters.threads.set(1)
    p.parameters.parallel.set(1)              # 1 = CPX_PARALLEL_DETERMINISTIC
    p.parameters.randomseed.set(SOLVER_SEED)
    p.parameters.emphasis.numerical.set(1)


# -- DP separation shared per step (built once over the current agent set) -----

def _sep_state(agent_list, cache):
    scopes = lane_scopes(cache, agent_list)
    order, _ = min_fill_order(agent_list, scopes)
    lf, _ = build_lane_factors(agent_list, cache)
    return order, lf


def _max_violation(agent_list, x, cache, state):
    """(max_viol, v(C)) for the most-violated core constraint of allocation x."""
    order, lf = state
    viol, combo = separate_violation_dp(agent_list, x, cache, order=order,
                                        lane_factors=lf)
    if not combo or len(combo) >= len(agent_list):
        return 0.0, None
    vC = cache[frozenset(combo)]
    if viol <= SEP_ABS_TOL + SEP_REL_TOL * abs(vC):
        return 0.0, None
    return viol, vC


def _dsfap_separator(state):
    """Separator for solve_subsidy_lexicographic_v2 reusing the per-step state."""
    order, lf = state

    def sep(agent_list, shapley, v, e_vals, generated, tol):
        w = {a: shapley[a] - e_vals[a] for a in agent_list}
        viol, combo = separate_violation_dp(agent_list, w, v, order=order,
                                            lane_factors=lf)
        if (viol > tol and 0 < len(combo) < len(agent_list)
                and frozenset(combo) not in generated):
            return [(viol, combo)]
        return []
    return sep


# -- Baselines with lazy DP cutting planes ------------------------------------

def solve_fairest_core_dp(agent_list, shapley, cache, vN, state):
    """min ||x-phi||^2 s.t. sum x = v(N) and the (lazily separated) core.

    Returns ``(allocation, "ok")``; or ``(None, reason)`` when no budget-balanced
    core point can be certified, with reason ``"core_empty"`` (CPLEX reports the
    QP infeasible) or ``"numeric"`` (a solve returns an "optimal" point that
    still violates an already-added cut, or the cut-round cap is hit). Never
    returns an allocation that violates a generated cut, so the caller's metric
    can never see a numerically-broken point."""
    cplex = import_cplex()
    n = len(agent_list)
    idx = {a: i for i, a in enumerate(agent_list)}
    p = cplex.Cplex()
    _silence(p)
    _deterministic(p)
    p.parameters.qpmethod.set(2)
    p.variables.add(obj=[-2.0 * shapley[a] for a in agent_list],
                    lb=[-cplex.infinity] * n, ub=[cplex.infinity] * n)
    p.objective.set_sense(p.objective.sense.minimize)
    p.objective.set_quadratic_coefficients([(i, i, 2.0) for i in range(n)])
    p.linear_constraints.add(lin_expr=[cplex.SparsePair(list(range(n)), [1.0] * n)],
                             senses=["E"], rhs=[vN])
    order, lf = state
    generated = set()
    for _ in range(4 * n + 50):
        p.solve()
        if p.solution.get_status() not in OK:
            return None, "core_empty"
        sol = p.solution.get_values()
        x = {a: sol[idx[a]] for a in agent_list}
        viol, combo = separate_violation_dp(agent_list, x, cache, order=order,
                                            lane_factors=lf)
        if not combo or len(combo) >= n:
            return x, "ok"
        vC = cache[frozenset(combo)]
        if viol <= SEP_ABS_TOL + SEP_REL_TOL * abs(vC):
            return x, "ok"                         # feasible within scaled tol
        if frozenset(combo) in generated:
            return None, "numeric"                 # solver ignores an added cut
        p.linear_constraints.add(
            lin_expr=[cplex.SparsePair([idx[a] for a in combo], [1.0] * len(combo))],
            senses=["L"], rhs=[vC])
        generated.add(frozenset(combo))
    return None, "numeric"                          # cut-round cap hit


def _add_cut(prob, cplex, idx, combo, rhs):
    prob.linear_constraints.add(
        lin_expr=[cplex.SparsePair([idx[a] for a in combo], [1.0] * len(combo))],
        senses=["L"], rhs=[rhs])


def solve_static_cos_dp(agent_list, shapley, cache, vN, state):
    """Lump-sum cost of stability with lazy DP core separation: min Delta s.t.
    sum x + Delta = v(N), core; ties among Delta*-optimal x broken by
    min ||x-phi||^2. Returns ``(allocation, Delta*, "ok")``; it falls back to
    ``(None, None, "numeric")`` only if the delta-LP itself fails or the
    (generous) cut-round cap is hit, both effectively unreachable in practice, so
    the caller's Shapley substitution -- which would fabricate a spurious CoS core
    violation -- is avoided by construction. Never returns an allocation that
    violates a generated cut.

    The min-norm QP is solved by dual simplex to match solve_fairest_core_dp, so
    a zero-subsidy step (core non-empty, Delta*=0) reproduces the fairest core
    bit-for-bit; barrier is a fallback on the ill-conditioned dense cut systems
    where dual simplex reports a false infeasible on a system the delta-LP proves
    feasible. If a solve still returns a point that numerically re-violates an
    already-added cut, the round retries with the delta-LP's own x, which is
    feasible for every generated cut and so can only be clean or expose a
    genuinely new coalition -- never a Shapley bail.

    Implementation note: naively alternating "solve the pure-Delta LP, feed
    its x to the separator" is correct but can need hundreds of cut rounds in
    practice, because that LP's objective doesn't involve x at all -- x is
    free to land on an arbitrary CPLEX vertex each round, so the cut sequence
    chases vertex artifacts rather than genuine core violations. Instead, each
    round re-derives x as the min-norm point *at that round's Delta* (a second,
    strictly-convex solve): this is still exact -- Delta_k from the pure LP is
    the true minimum under the cuts added so far regardless of which x
    realizes it, and once a Delta_k-optimal x also satisfies every true core
    cut, Delta_k is provably the global Delta* (a feasible point witnesses
    that the relaxation's optimum is achieved on the full problem) -- but
    picking a canonical, well-defined x every round avoids the vertex-chasing
    that otherwise blows the cut-round budget."""
    cplex = import_cplex()
    n = len(agent_list)
    idx = {a: i for i, a in enumerate(agent_list)}
    order, lf = state

    # Pure-Delta LP: x free, delta >= 0, minimize delta.
    lp = cplex.Cplex()
    _silence(lp)
    _deterministic(lp)
    lp.parameters.lpmethod.set(2)
    lp.variables.add(obj=[0.0] * n + [1.0],
                     lb=[-cplex.infinity] * n + [0.0],
                     ub=[cplex.infinity] * (n + 1))
    lp.objective.set_sense(lp.objective.sense.minimize)
    lp.linear_constraints.add(
        lin_expr=[cplex.SparsePair(list(range(n + 1)), [1.0] * (n + 1))],
        senses=["E"], rhs=[vN])

    # Min-norm-at-Delta QP: for the current round's Delta_k, the x minimizing
    # ||x-phi||^2. Its RHS is updated every round instead of rebuilding; its
    # method is chosen per round in the loop (dual simplex primary, barrier
    # fallback -- see docstring).
    qp = cplex.Cplex()
    _silence(qp)
    _deterministic(qp)
    qp.variables.add(obj=[-2.0 * shapley[a] for a in agent_list],
                     lb=[-cplex.infinity] * n, ub=[cplex.infinity] * n)
    qp.objective.set_sense(qp.objective.sense.minimize)
    qp.objective.set_quadratic_coefficients([(i, i, 2.0) for i in range(n)])
    rhs_row = qp.linear_constraints.add(
        lin_expr=[cplex.SparsePair(list(range(n)), [1.0] * n)],
        senses=["E"], rhs=[vN])[0]

    generated = set()
    for _ in range(12 * n + 100):
        lp.solve()
        if lp.solution.get_status() not in OK:
            return None, None, "numeric"
        lpvals = lp.solution.get_values()
        delta_k = lpvals[n]
        x_lp = {a: lpvals[idx[a]] for a in agent_list}   # cut-feasible at delta_k
        qp.linear_constraints.set_rhs(rhs_row, vN - delta_k)
        qp.parameters.qpmethod.set(2)                     # dual simplex (matches fairest core)
        qp.solve()
        if qp.solution.get_status() not in OK:
            qp.parameters.qpmethod.set(4)                 # barrier fallback on false infeasible
            qp.solve()
        if qp.solution.get_status() in OK:
            sol = qp.solution.get_values()
            x = {a: sol[idx[a]] for a in agent_list}
        else:
            x = x_lp                                      # both methods failed: LP backstop
        # Separate; if the chosen x numerically re-violates an already-added cut
        # (a QP conditioning artifact), retry once with the delta-LP's own x. It
        # satisfies every generated cut, so it is either clean or exposes a
        # genuinely new coalition -- never the Shapley bail that would fabricate a
        # spurious CoS violation.
        for attempt in (0, 1):
            viol, combo = separate_violation_dp(agent_list, x, cache, order=order,
                                                lane_factors=lf)
            if not combo or len(combo) >= n:
                return x, delta_k, "ok"
            vC = cache[frozenset(combo)]
            if viol <= SEP_ABS_TOL + SEP_REL_TOL * abs(vC):
                return x, delta_k, "ok"
            if frozenset(combo) not in generated:
                break                                     # genuine new cut: add below
            if attempt == 0:
                x = x_lp                                  # QP point re-violated a cut: use x_LP
            else:
                return None, None, "numeric"              # x_LP re-violates too: true cycle
        _add_cut(lp, cplex, idx, combo, vC)
        _add_cut(qp, cplex, idx, combo, vC)
        generated.add(frozenset(combo))
    return None, None, "numeric"


# -- One (structure, seed) trajectory -----------------------------------------

def _l2(x, shapley, agent_list):
    return math.sqrt(sum((x[a] - shapley[a]) ** 2 for a in agent_list))


def run_cell(name, label, gen_func, is_dense, n, seed):
    forwarders, _roles = gen_func(n=n, seed=seed)
    order = list(range(n))
    v = LazyCoalitionCache(forwarders, threads=1, solver="ffd")
    if not is_dense:
        v.precompute_all()
    dec = (ShapleyDecomposer(v, l_max=DENSE_L_MAX, mc_samples=DENSE_MC, seed=seed)
           if is_dense else ShapleyDecomposer(v, l_max=SPARSE_L_MAX))

    prev = {m: None for m in MECHS}
    cons = {m: 0 for m in MECHS}
    max_stab = {m: 0.0 for m in MECHS}
    stab_series = {m: [] for m in MECHS}  # per-step worst-coalition violation %
    n_core_empty = 0        # fairest_core steps with a genuinely empty core
    n_numeric_fallback = 0  # fairest_core steps bailing on a broken solve
    n_cos_delta_pos = 0     # static_cos steps with Delta* > 0 (core empty)
    n_static_cos_fallback = 0  # static_cos steps bailing on a broken solve
    last = {}
    # dsfap constraint-generation rounds, accumulated over ALL arrival steps
    # (per-step overwriting would report only the final step, which typically
    # separates nothing once consistency has carried the allocation into the core)
    cg = {"rounds_lp": 0, "rounds_qp": 0, "cuts_lp": 0, "cuts_qp": 0,
          "steps_with_qp_round": 0}
    mc_share = {}      # frozen online marginal cost per agent (set at its arrival)
    prev_vN = 0.0      # v(N_{t-1}); v(empty) = 0
    t0 = time.time()

    for t, j in enumerate(order):
        agent_list = list(order[:t + 1])
        shap = dec.add_agent(j)
        vN = v[frozenset(agent_list)]
        mc_share[j] = vN - prev_vN     # marginal cost of the arriver, frozen
        prev_vN = vN
        state = _sep_state(agent_list, v)

        alloc = {}
        # dsfap (prev["dsfap"] holds step t-1's allocation for the consistency rows)
        subs, _st = solve_subsidy_lexicographic_v2(
            agent_list, shap, v, prev["dsfap"],
            mode="lazy", separator=_dsfap_separator(state))
        assert (_st["n_cg_iterations_lp"] + _st["n_cg_iterations_qp"]
                == _st["n_cg_iterations"])
        cg["rounds_lp"] += _st["n_cg_iterations_lp"]
        cg["rounds_qp"] += _st["n_cg_iterations_qp"]
        cg["cuts_lp"] += _st["n_cuts_added_lp"]
        cg["cuts_qp"] += _st["n_cuts_added_qp"]
        cg["steps_with_qp_round"] += 1 if _st["n_cg_iterations_qp"] else 0
        alloc["dsfap"] = {a: shap[a] - subs[a] for a in agent_list}
        # shapley
        alloc["shapley_only"] = {a: shap[a] for a in agent_list}
        # fairest core (Shapley fallback if no budget-balanced core point)
        fc, fc_reason = solve_fairest_core_dp(agent_list, shap, v, vN, state)
        if fc is None:
            if fc_reason == "core_empty":
                n_core_empty += 1
            else:
                n_numeric_fallback += 1
            fc = {a: shap[a] for a in agent_list}
        alloc["fairest_core"] = fc
        # static cost of stability (Shapley fallback if the solve bails)
        sc, _delta, sc_reason = solve_static_cos_dp(agent_list, shap, v, vN, state)
        if sc is None:
            n_static_cos_fallback += 1
            sc = {a: shap[a] for a in agent_list}
        elif _delta > TOL:
            n_cos_delta_pos += 1
        alloc["static_cos"] = sc
        # online marginal cost (frozen at arrival; telescopes to v(N_t))
        alloc["online_mc"] = {a: mc_share[a] for a in agent_list}

        for m in MECHS:
            x = alloc[m]
            # stability (max violation % of v(C)); core-feasible mechs ~ 0
            mv, vC = _max_violation(agent_list, x, v, state)
            step_pct = mv / vC * 100.0 if (vC and vC > 0) else 0.0
            stab_series[m].append(step_pct)
            if vC and vC > 0:
                max_stab[m] = max(max_stab[m], mv / vC * 100.0)
            # consistency: x_i(t) > x_i(t-1)
            if prev[m] is not None:
                for a in agent_list:
                    if a in prev[m] and x[a] > prev[m][a] + TOL:
                        cons[m] += 1
            prev[m] = dict(x)
            last[m] = x

    out = {"seed": seed, "wall_s": time.time() - t0,
           "n_core_empty": n_core_empty,
           "n_numeric_fallback": n_numeric_fallback,
           "n_cos_delta_pos": n_cos_delta_pos,
           "n_static_cos_fallback": n_static_cos_fallback,
           # Outcome at the FINAL step (loop variables hold t = n-1 here).
           # "ok" means the baseline returned a genuine allocation, so its
           # final_l2 measures the mechanism rather than the Shapley fallback.
           "fc_final_reason": fc_reason,
           "cos_final_reason": sc_reason,
           "dsfap_cg": dict(cg, n_steps=len(order)),
           "mechanisms": {}}
    for m in MECHS:
        x = last[m]
        total_sub = vN - sum(x.values())
        out["mechanisms"][m] = {
            "final_subsidy_pct": total_sub / vN * 100.0 if vN > 0 else 0.0,
            "final_l2": _l2(x, last["shapley_only"], list(range(n))),
            "max_stab_pct": max_stab[m],
            "n_cons_violations": cons[m],
            # cumulative stability: sum over steps of the per-step worst-
            # coalition violation % ("percentage-step" units)
            "cum_stab_pct": sum(stab_series[m]),
            "n_stab_viol_steps": sum(1 for s in stab_series[m] if s > 0.0),
            "stab_pct_series": stab_series[m],
        }
    print(f"  [{name}] seed {seed}: "
          + "  ".join(f"{m[:5]} sub={out['mechanisms'][m]['final_subsidy_pct']:.2f}"
                      f"/stab={out['mechanisms'][m]['max_stab_pct']:.1f}"
                      f"/cons={out['mechanisms'][m]['n_cons_violations']}"
                      for m in MECHS)
          + f"  wall={out['wall_s']:.0f}s", flush=True)
    return name, out


def _task(args):
    """run_cell in a worker, returning any failure as text.

    A CPLEX error instance holds SWIG pointers, and ``multiprocessing`` pickles
    the exception *object* to carry it back to the parent (the traceback is
    already a string). So letting one propagate replaces the real error with an
    opaque ``MaybeEncodingError: cannot pickle 'SwigPyObject'`` and the actual
    cause is lost. Format it here, where the object still exists.
    """
    try:
        return run_cell(*args)
    except Exception:
        name, _label, _gen, _dense, _n, seed = args
        return name, {"seed": seed, "error": traceback.format_exc()}


# -- Aggregate + main ---------------------------------------------------------

def _mean(xs):
    return sum(xs) / len(xs)


def _std(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    n_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    seed_start = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    structs = (sys.argv[4].split(",") if len(sys.argv) > 4
               else list(STRUCTURES))
    bad = [s for s in structs if s not in STRUCTURES]
    if bad:
        sys.exit(f"unknown structure(s) {bad}; choose from {list(STRUCTURES)}")
    seeds = list(range(seed_start, seed_start + n_seeds))
    print(f"Experiment 4 (v3): Baselines at n={n}, seeds {seeds}, "
          f"structures {structs}\n")

    tasks = [(name, STRUCTURES[name][0], STRUCTURES[name][1],
              STRUCTURES[name][2], n, seed)
             for seed in seeds
             for name in structs]
    per = {name: [] for name in structs}
    t0 = time.time()
    with Pool(processes=min(len(tasks), THREADS)) as pool:
        for name, rec in pool.map(_task, tasks):
            per[name].append(rec)

    # Keep whatever finished. A sweep costs hours, so one bad seed must not
    # discard the rest: failures are split out, reported loudly, and recorded in
    # the JSON, while the successful cells are aggregated and written normally.
    failures = []
    for name in per:
        for r in per[name]:
            if "error" in r:
                failures.append({"structure": name, "seed": r["seed"],
                                 "error": r["error"]})
        per[name] = [r for r in per[name] if "error" not in r]

    for f in failures:
        print(f"\n=== FAILED {f['structure']} seed {f['seed']} ===\n{f['error']}",
              file=sys.stderr)
    if failures and not any(per.values()):
        sys.exit(f"all {len(tasks)} cells failed (tracebacks above); nothing written")

    aggregates = {}
    for name in structs:
        recs = per[name]
        if not recs:                    # every seed of this structure failed
            continue
        agg = {"label": STRUCTURES[name][0],
               "n_seeds_completed": len(recs),
               "seeds_completed": sorted(r["seed"] for r in recs),
               "n_core_empty_mean": _mean([r["n_core_empty"] for r in recs]),
               "n_numeric_fallback_mean": _mean([r["n_numeric_fallback"] for r in recs]),
               "n_cos_delta_pos_mean": _mean([r["n_cos_delta_pos"] for r in recs]),
               "n_static_cos_fallback_mean": _mean([r["n_static_cos_fallback"] for r in recs])}
        for m in MECHS:
            for key in ("final_subsidy_pct", "final_l2", "max_stab_pct",
                        "n_cons_violations", "cum_stab_pct", "n_stab_viol_steps"):
                vals = [r["mechanisms"][m][key] for r in recs]
                agg[f"{m}.{key}.mean"] = _mean(vals)
                agg[f"{m}.{key}.std"] = _std(vals)
        aggregates[name] = agg

    print(f"\n{'='*70}\nAGGREGATE ({n_seeds} seeds requested)\n{'='*70}")
    for name in structs:
        if name not in aggregates:
            print(f"\n{STRUCTURES[name][0]}: NO CELLS COMPLETED")
            continue
        a = aggregates[name]
        print(f"\n{a['label']}  [{a['n_seeds_completed']}/{n_seeds} seeds]:")
        for m in MECHS:
            print(f"  {m:<13} sub%={a[f'{m}.final_subsidy_pct.mean']:6.2f}  "
                  f"l2={a[f'{m}.final_l2.mean']:9.0f}  "
                  f"maxStab%={a[f'{m}.max_stab_pct.mean']:6.2f}  "
                  f"#cons={a[f'{m}.n_cons_violations.mean']:5.1f}")
        print(f"  [diag] core_empty={a['n_core_empty_mean']:.1f}  "
              f"numeric_fallback={a['n_numeric_fallback_mean']:.2f}  "
              f"cos_delta_pos={a['n_cos_delta_pos_mean']:.1f}  "
              f"static_cos_fallback={a['n_static_cos_fallback_mean']:.2f}  "
              f"(want core_empty≈cos_delta_pos, numeric_fallback≈0, "
              f"static_cos_fallback≈0)")

    # Batch-scoped filename so a seed sweep accumulates instead of clobbering;
    # the legacy default invocation keeps writing results.json.
    if seed_start == 42 and n_seeds == 10 and structs == list(STRUCTURES):
        fname = "results.json"
    else:
        fname = f"results_n{n}_s{seeds[0]}-{seeds[-1]}"
        if structs != list(STRUCTURES):
            fname += "_" + "+".join(structs)
        fname += ".json"
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, fname), "w") as f:
        json.dump({"experiment": "exp4_baselines_v3", "n_forwarders": n,
                   "n_seeds": n_seeds, "seeds": seeds, "structures": structs,
                   "timestamp": datetime.now().isoformat(),
                   "total_wall_s": time.time() - t0,
                   "n_failed_cells": len(failures), "failures": failures,
                   "aggregates": aggregates, "per_structure": per}, f, indent=2)
    print(f"\nSaved {os.path.join(DATA_DIR, fname)}")
    if failures:
        done = sum(len(v) for v in per.values())
        print(f"\n{'!'*70}\n{len(failures)} of {len(tasks)} cells FAILED; "
              f"{done} succeeded and were written.\nFailed: "
              + ", ".join(f"{f['structure']}/{f['seed']}" for f in failures)
              + f"\nTracebacks are above and in the JSON's 'failures' key. "
                f"Re-run just these seeds to fill the gaps.\n{'!'*70}")


if __name__ == "__main__":
    main()
