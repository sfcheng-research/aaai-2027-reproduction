"""Sparse whole-mechanism timing, including separate independent recertification. Uses the historical table and elimination kernels for this measurement series."""
import argparse
import json
import os
import platform
import random
import resource
import socket
import sys
import time
from datetime import datetime

from src.timing.reference.lazy_coalition import LazyCoalitionCache
from src.timing.reference.separation_dp import (lane_scopes, make_dp_separator,
                                     min_fill_order, separate_violation_dp)
from src.core.shapley_decomposed import ShapleyDecomposer
from src.core.subsidy_solver_v2 import solve_subsidy_lexicographic_v2
from src.scenarios.scenario_scalable import generate_scenario, scenario_stats

TOL = 1e-6
# getrusage().ru_maxrss unit: bytes on darwin, kilobytes on linux.
RSS_DIV = 2**20 if sys.platform == "darwin" else 2**10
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


def run_one(n, seed, order_kind):
    forwarders = generate_scenario(n, seed=seed, mode="sparse", max_lane=10)
    stats = scenario_stats(forwarders)

    t0, c0 = time.perf_counter(), time.process_time()
    v = LazyCoalitionCache(forwarders, threads=1, solver="ffd")
    v.precompute_all()
    pre_wall, pre_cpu = time.perf_counter() - t0, time.process_time() - c0

    decomposer = ShapleyDecomposer(v, l_max=99)      # exact on every lane (L <= 10)
    separator = make_dp_separator()
    order = list(range(n))
    if order_kind == "random":
        random.Random(seed).shuffle(order)

    prev, steps = None, []
    for t, agent in enumerate(order):
        agents = order[:t + 1]

        tm, cm = time.perf_counter(), time.process_time()
        ts = time.perf_counter()
        phi = decomposer.add_agent(agent)
        t_shap = time.perf_counter() - ts

        ts = time.perf_counter()
        e, st = solve_subsidy_lexicographic_v2(
            agents, phi, v, prev, mode="lazy", n_jobs=1, separator=separator)
        t_solve = time.perf_counter() - ts
        mech_wall, mech_cpu = time.perf_counter() - tm, time.process_time() - cm

        x = {i: phi[i] - e[i] for i in agents}
        ts, cs = time.perf_counter(), time.process_time()
        viol, _ = separate_violation_dp(agents, x, v)   # max_C sum_C x - v(C), fresh
        t_cert, c_cert = time.perf_counter() - ts, time.process_time() - cs
        cons = (max(x[i] - prev[i] for i in prev) if prev else 0.0)

        vN = v[frozenset(agents)]
        steps.append({
            "t": t + 1,
            "shapley_s": t_shap,
            "solve_s": t_solve,
            "mech_s": mech_wall, "mech_cpu_s": mech_cpu,
            "lp_s": st["lp_time"], "qp_s": st["qp_time"],
            "sep_s": st["separation_time"],
            "cuts_lp": st["n_cuts_added_lp"], "cuts_qp": st["n_cuts_added_qp"],
            "rounds_lp": st["n_cg_iterations_lp"], "rounds_qp": st["n_cg_iterations_qp"],
            "cert_s": t_cert, "cert_cpu_s": c_cert,
            "max_violation": max(viol, 0.0),
            "max_cons_increase": cons,
            "subsidy_pct": sum(e.values()) / vN * 100 if vN > 0 else 0.0,
        })
        prev = x

    tw = time.perf_counter()
    _, final_width = min_fill_order(order, lane_scopes(v, order))
    width_s = time.perf_counter() - tw

    mech_wall = sum(s["mech_s"] for s in steps)
    mech_cpu = sum(s["mech_cpu_s"] for s in steps)
    per_arrival = sorted(s["mech_s"] for s in steps)
    return {
        "n": n, "seed": seed, "order": order_kind, "scenario": stats,
        "precompute_wall_s": pre_wall, "precompute_cpu_s": pre_cpu,
        "mechanism_wall_s": mech_wall, "mechanism_cpu_s": mech_cpu,
        "pipeline_wall_s": pre_wall + mech_wall,
        "pipeline_cpu_s": pre_cpu + mech_cpu,
        "certify_wall_s": sum(s["cert_s"] for s in steps),
        "certify_cpu_s": sum(s["cert_cpu_s"] for s in steps),
        "per_arrival_median_s": per_arrival[len(per_arrival) // 2],
        "per_arrival_max_s": per_arrival[-1],
        "shapley_total_s": sum(s["shapley_s"] for s in steps),
        "lp_total_s": sum(s["lp_s"] for s in steps),
        "qp_total_s": sum(s["qp_s"] for s in steps),
        "sep_total_s": sum(s["sep_s"] for s in steps),
        "cuts_total": sum(s["cuts_lp"] + s["cuts_qp"] for s in steps),
        "cuts_qp_total": sum(s["cuts_qp"] for s in steps),
        "max_cuts_one_arrival": max(s["cuts_lp"] + s["cuts_qp"] for s in steps),
        "max_violation": max(s["max_violation"] for s in steps),
        "max_cons_increase": max(s["max_cons_increase"] for s in steps),
        "final_subsidy_pct": steps[-1]["subsidy_pct"],
        "final_width": final_width, "width_s": width_s,
        # ru_maxrss is in bytes on macOS but in KB on Linux. JSONs written before
        # this fix carry no "rss_div"; collect.py rescales those by platform.
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / RSS_DIV,
        "rss_div": RSS_DIV,
        "steps": steps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("ns", type=int, nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--orders", nargs="+", default=["index", "random"])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    host_start = host_info()
    for n in a.ns:
        runs = []
        for seed in a.seeds:
            for order_kind in a.orders:
                r = run_one(n, seed, order_kind)
                runs.append(r)
                print(f"n={n} seed={seed} order={order_kind}: pre={r['precompute_wall_s']:.1f}s "
                      f"mech={r['mechanism_wall_s']:.1f}s wall / {r['mechanism_cpu_s']:.1f}s cpu "
                      f"(median/arrival {r['per_arrival_median_s']*1e3:.0f} ms, max "
                      f"{r['per_arrival_max_s']*1e3:.0f} ms) cert={r['certify_wall_s']:.1f}s "
                      f"cuts={r['cuts_total']} (qp {r['cuts_qp_total']}) "
                      f"maxViol={r['max_violation']:.2e} maxConsInc={r['max_cons_increase']:.2e} "
                      f"E*%={r['final_subsidy_pct']:.2f} L={r['scenario']['max_lane']} "
                      f"width={r['final_width']}", flush=True)
        if len(a.seeds) == 1 and len(a.orders) == 1:
            fn = f"e2e_n{n}_s{a.seeds[0]}_{a.orders[0]}.json"
        else:
            fn = f"e2e_n{n}.json"
        with open(os.path.join(a.out_dir, fn), "w") as f:
            json.dump({"timestamp": datetime.now().isoformat(), "argv": sys.argv,
                       "host_start": host_start, "host_end": host_info(),
                       "runs": runs}, f, indent=1)


if __name__ == "__main__":
    main()
