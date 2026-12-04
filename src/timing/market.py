"""Market-structure timing and post-QP/capped-Shapley audit. Uses the historical table and elimination kernels for this measurement series."""

import json
import os
import platform
import socket
import sys
import time
import traceback
from multiprocessing import Pool

from src.timing.reference.lazy_coalition import LazyCoalitionCache
from src.timing.reference.separation_dp import (build_lane_factors, min_fill_order,
                                     separate_violation_dp)
from src.core.shapley_decomposed import ShapleyDecomposer
from src.core.subsidy_solver_v2 import solve_subsidy_lexicographic_v2
from src.scenarios.scenario_flexible import STRUCTURES

DENSE_L_MAX, DENSE_MC = 16, 4000      # as exp2_v3 / exp4_v3
SPARSE_L_MAX = 99
SEP_ABS_TOL, SEP_REL_TOL = 1e-6, 1e-6  # as exp4_v3._max_violation
CONS_TOL = 1e-6                        # as exp4_v3.TOL
ENV_KEYS = ("DSFAP_CPLEX_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS")


def host_info():
    try:
        load = os.getloadavg()
    except (AttributeError, OSError):
        load = None
    return {"hostname": socket.gethostname(), "platform": platform.platform(),
            "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "loadavg": load, "python": sys.version.split()[0],
            "env": {k: os.environ.get(k) for k in ENV_KEYS},
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


def make_timed_separator(rec):
    """Same logic as separation_dp.make_dp_separator, with timing hooks."""
    state = {}

    def separator(agent_list, shapley, v, e_vals, generated, tol):
        agents = tuple(agent_list)
        if state.get("key") != agents:
            t0 = time.perf_counter()
            lane_factors, scopes = build_lane_factors(agents, v)
            order, width = min_fill_order(agents, scopes)
            rec["t_build"] += time.perf_counter() - t0
            rec["width"] = width
            state.clear()
            state.update(key=agents, order=order, lane_factors=lane_factors)
        t0 = time.perf_counter()
        w = {a: shapley[a] - e_vals[a] for a in agents}
        viol, combo = separate_violation_dp(
            agents, w, v, order=state["order"],
            lane_factors=state["lane_factors"])
        rec["_last_ve"] = time.perf_counter() - t0
        if (viol > tol and 0 < len(combo) < len(agents)
                and frozenset(combo) not in generated):
            return [(viol, combo)]
        return []

    return separator, state


def global_max_violation(agent_list, x, v, order, lane_factors):
    """(viol, rel_pct, coalition) of the most-overcharged proper coalition."""
    viol, combo = separate_violation_dp(agent_list, x, v, order=order,
                                        lane_factors=lane_factors)
    if not combo or len(combo) >= len(agent_list):
        return max(viol, 0.0), 0.0, ()
    vC = v[frozenset(combo)]
    rel = viol / vC * 100.0 if vC > 0 else 0.0
    return viol, rel, tuple(combo)


def run_cell(args):
    name, n, seed = args
    try:
        return _run_cell(name, n, seed)
    except Exception:
        return {"structure": name, "seed": seed, "error": traceback.format_exc()}


def _run_cell(name, n, seed):
    label, gen_func, is_dense = STRUCTURES[name]
    t_cell0, c_cell0 = time.perf_counter(), time.process_time()
    forwarders, _roles = gen_func(n=n, seed=seed)
    t0, c0 = time.perf_counter(), time.process_time()
    v = LazyCoalitionCache(forwarders, threads=1, solver="ffd")
    if not is_dense:
        v.precompute_all()
    t_cache_init = time.perf_counter() - t0
    c_cache_init = time.process_time() - c0
    dec = (ShapleyDecomposer(v, l_max=DENSE_L_MAX, mc_samples=DENSE_MC, seed=seed)
           if is_dense else ShapleyDecomposer(v, l_max=SPARSE_L_MAX))
    max_lane = max(len(v.lane_agents(tl)) for tl in v.lanes)

    rec = {}
    sep, sep_state = make_timed_separator(rec)

    def trace_cb(ev):
        if ev.get("event") == "separate":
            rec["t_ve_" + ev["stage"]] += rec.pop("_last_ve", 0.0)

    order = list(range(n))
    prev = None
    prev_cc = {}
    steps = []
    for t, j in enumerate(order):
        agent_list = list(order[:t + 1])
        rec.clear()
        rec.update(t_build=0.0, t_ve_LP=0.0, t_ve_QP=0.0, width=None)

        t_step0, c_step0 = time.perf_counter(), time.process_time()
        t0, c0 = time.perf_counter(), time.process_time()
        shap = dec.add_agent(j)
        t_shap, c_shap = time.perf_counter() - t0, time.process_time() - c0
        t0, c0 = time.perf_counter(), time.process_time()
        subs, st = solve_subsidy_lexicographic_v2(
            agent_list, shap, v, prev, mode="lazy", separator=sep,
            trace=trace_cb)
        t_solve, c_solve = time.perf_counter() - t0, time.process_time() - c0
        t_step, c_step = (time.perf_counter() - t_step0,
                          time.process_time() - c_step0)

        # ---- audit below is NOT part of the mechanism's timed work ----
        t0, c0 = time.perf_counter(), time.process_time()
        x = {a: shap[a] - subs[a] for a in agent_list}
        vN = v[frozenset(agent_list)]
        if len(agent_list) >= 2:
            if sep_state.get("key") != tuple(agent_list):
                lf, scopes = build_lane_factors(agent_list, v)
                od, _ = min_fill_order(agent_list, scopes)
            else:
                lf, od = sep_state["lane_factors"], sep_state["order"]
            viol, rel, combo = global_max_violation(agent_list, x, v, od, lf)
            vC = v[frozenset(combo)] if combo else 0.0
            cert_ok = viol <= SEP_ABS_TOL + SEP_REL_TOL * abs(vC)
            cc = {a: (min(shap[a], prev_cc[a]) if a in prev_cc else shap[a])
                  for a in agent_list}
            cviol, crel, ccombo = global_max_violation(agent_list, cc, v, od, lf)
            cvC = v[frozenset(ccombo)] if ccombo else 0.0
            cc_ok = cviol <= SEP_ABS_TOL + SEP_REL_TOL * abs(cvC)
        else:
            viol = rel = 0.0
            cert_ok = True
            cc = {a: shap[a] for a in agent_list}
            cviol = crel = 0.0
            cc_ok = True
        cons_excess = 0.0
        n_cons = 0
        if prev:
            for a in agent_list:
                if a in prev:
                    d = x[a] - prev[a]
                    cons_excess = max(cons_excess, d)
                    if d > CONS_TOL:
                        n_cons += 1
        min_sub = min(subs.values())
        t_audit, c_audit = time.perf_counter() - t0, time.process_time() - c0
        steps.append({
            "t": t + 1,
            "E_star": st["E_star"], "qp_total": st["qp_total"],
            "budget_gap": st["budget_gap"],
            "subsidy_pct": st["qp_total"] / vN * 100.0 if vN > 0 else 0.0,
            "rounds_lp": st["n_cg_iterations_lp"],
            "rounds_qp": st["n_cg_iterations_qp"],
            "cuts_lp": st["n_cuts_added_lp"], "cuts_qp": st["n_cuts_added_qp"],
            "t_shapley": t_shap, "t_shapley_cpu": c_shap,
            "t_solve": t_solve, "t_solve_cpu": c_solve,
            "t_lp": st["lp_time"], "t_qp": st["qp_time"],
            "t_sep_wall": st["separation_time"], "t_build": rec["t_build"],
            "t_ve_lp": rec["t_ve_LP"], "t_ve_qp": rec["t_ve_QP"],
            "t_step": t_step, "t_step_cpu": c_step,
            "t_audit": t_audit, "t_audit_cpu": c_audit,
            "width": rec["width"],
            "cert_viol": viol, "cert_rel_pct": rel, "cert_ok": bool(cert_ok),
            "cons_max_excess": cons_excess, "n_cons_viol": n_cons,
            "min_subsidy": min_sub,
            "cc_viol": cviol, "cc_rel_pct": crel, "cc_ok": bool(cc_ok),
            "cc_subsidy_pct": (vN - sum(cc.values())) / vN * 100.0 if vN > 0 else 0.0,
        })
        prev = dict(x)
        prev_cc = dict(cc)

    return {
        "structure": name, "label": label, "seed": seed, "n": n,
        "max_lane": max_lane, "used_mc": bool(dec.mc_lanes),
        "t_cache_init": t_cache_init, "t_cache_init_cpu": c_cache_init,
        # run = cache init/precompute + every arrival step; audit excluded
        "t_run_wall": t_cache_init + sum(s["t_step"] for s in steps),
        "t_run_cpu": c_cache_init + sum(s["t_step_cpu"] for s in steps),
        "t_audit_wall": sum(s["t_audit"] for s in steps),
        "t_total_cell": time.perf_counter() - t_cell0,
        "t_total_cell_cpu": time.process_time() - c_cell0,
        "final_subsidy_pct": steps[-1]["subsidy_pct"],
        "final_width": steps[-1]["width"],
        "steps": steps,
    }


def main():
    out, structs, seed_start, n_seeds, workers = sys.argv[1:6]
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 30
    structs = structs.split(",")
    seeds = list(range(int(seed_start), int(seed_start) + int(n_seeds)))
    tasks = [(s, n, sd) for s in structs for sd in seeds]
    host_start = host_info()
    t0 = time.time()
    with Pool(processes=min(int(workers), len(tasks))) as pool:
        cells = []
        for res in pool.imap_unordered(run_cell, tasks):
            cells.append(res)
            if "error" in res:
                print("ERROR", res["structure"], res["seed"], res["error"], flush=True)
            else:
                ss = res["steps"]
                print(f"{res['structure']} seed {res['seed']}: "
                      f"final sub%={res['final_subsidy_pct']:.3f} "
                      f"qp-rounds-steps={sum(1 for s in ss if s['rounds_qp'])} "
                      f"cert_ok={all(s['cert_ok'] for s in ss)} "
                      f"cons={sum(s['n_cons_viol'] for s in ss)} "
                      f"run={res['t_run_wall']:.1f}s wall / "
                      f"{res['t_run_cpu']:.1f}s cpu", flush=True)
    cells.sort(key=lambda r: (r["structure"], r["seed"]))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"argv": sys.argv, "wall_s": time.time() - t0,
                   "host_start": host_start, "host_end": host_info(),
                   "cells": cells}, f, indent=1)
    print(f"wrote {out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
