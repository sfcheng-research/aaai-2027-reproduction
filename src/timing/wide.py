"""Build the wide-lane tables once per instance and run single-core arrival orders. See REPRODUCE.md for the full matrix."""
import argparse
import json
import os
import platform
import random
import re
import resource
import socket
import sys
import time
from datetime import datetime

from src.core.lazy_coalition import LazyCoalitionCache
from src.core.separation_dp import (lane_scopes, make_dp_separator,
                                     min_fill_order, separate_violation_dp)
from src.core.shapley_decomposed import ShapleyDecomposer
from src.core.subsidy_solver_v2 import solve_subsidy_lexicographic_v2
from src.scenarios.scenario_flexible import STRUCTURES
from src.scenarios.scenario_scalable import generate_scenario, scenario_stats

L_MAX, MC_SAMPLES = 16, 4000
RSS_DIV = 2**20 if sys.platform == "darwin" else 2**10   # ru_maxrss: B on mac, KB on linux
ENV_KEYS = ("DSFAP_CPLEX_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS")


def host_info():
    try:
        load = os.getloadavg()
    except (AttributeError, OSError):
        load = None
    return {"hostname": socket.gethostname(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "loadavg": load,
            "python": sys.version.split()[0],
            "env": {k: os.environ.get(k) for k in ENV_KEYS},
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / RSS_DIV


def instance(name):
    m = re.fullmatch(r"sparse_n(\d+)_L(\d+)_s(\d+)", name)
    if m:
        n, L, seed = map(int, m.groups())
        return generate_scenario(n, seed=seed, mode="sparse", max_lane=L), n, seed
    m = re.fullmatch(r"homog_n(\d+)_s(\d+)", name)
    if m:
        n, seed = map(int, m.groups())
        fw, _ = STRUCTURES["C_homogeneous"][1](n, seed)
        return fw, n, seed
    raise SystemExit(f"unknown instance name {name!r}")


def build(a):
    fw, n, seed = instance(a.inst)
    stats = scenario_stats(fw)
    host_start = host_info()
    t0, c0 = time.perf_counter(), time.process_time()
    v = LazyCoalitionCache(fw, threads=1, solver="ffd")
    if a.workers < 1:
        raise ValueError("The number of build workers must be positive")
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    v.precompute_all(workers=a.workers, chunk=a.chunk)
    if a.workers == 1:
        # No child process exists for a serial build. Charge its own CPU time.
        by_lane = {lane: 1 << len(v.lane_agents(lane)) for lane in v.lanes}
        measured = {"workers": 1, "chunk": a.chunk, "entries": sum(by_lane.values()),
                    "per_lane": by_lane, "wall_s": time.perf_counter()-start_wall,
                    "children_cpu_s": 0.0, "build_cpu_s": time.process_time()-start_cpu}
    else:
        measured = dict(v.build_stats)
        measured["build_cpu_s"] = measured["children_cpu_s"]
    tdir = os.path.join(a.out, "tables", a.inst)
    ts = time.perf_counter()
    v.save_tables(tdir)
    rec = {"inst": a.inst, "n": n, "seed": seed, "scenario": stats,
           "build": measured,
           "parent_wall_s": time.perf_counter() - t0,
           "parent_cpu_s": time.process_time() - c0,
           "save_s": time.perf_counter() - ts, "tables_dir": tdir,
           "peak_rss_mb": peak_rss_mb(), "rss_div": RSS_DIV,
           "host_start": host_start, "host_end": host_info(),
           "timestamp": datetime.now().isoformat(), "argv": sys.argv}
    os.makedirs(os.path.join(a.out, "build"), exist_ok=True)
    with open(os.path.join(a.out, "build", f"{a.inst}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    b = measured
    print(f"build {a.inst}: {b['entries']:,} entries, L={stats['max_lane']}, "
          f"{b['wall_s']/60:.1f} min wall at {b['workers']} workers, "
          f"{b['build_cpu_s']/3600:.2f} CPU-h", flush=True)


def run(a):
    fw, n, seed = instance(a.inst)
    stats = scenario_stats(fw)
    host_start = host_info()

    t0, c0 = time.perf_counter(), time.process_time()
    v = LazyCoalitionCache(fw, threads=1, solver="ffd")
    v.load_tables(os.path.join(a.out, "tables", a.inst))
    pre_wall, pre_cpu = time.perf_counter() - t0, time.process_time() - c0

    decomposer = ShapleyDecomposer(v, l_max=L_MAX, mc_samples=MC_SAMPLES, seed=seed)
    separator = make_dp_separator()
    order = list(range(n))
    if a.order == "random":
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
        viol, _ = separate_violation_dp(agents, x, v)
        t_cert, c_cert = time.perf_counter() - ts, time.process_time() - cs
        cons = (max(x[i] - prev[i] for i in prev) if prev else 0.0)
        vN = v[frozenset(agents)]
        steps.append({
            "t": t + 1, "shapley_s": t_shap, "solve_s": t_solve,
            "mech_s": mech_wall, "mech_cpu_s": mech_cpu,
            "lp_s": st["lp_time"], "qp_s": st["qp_time"],
            "sep_s": st["separation_time"],
            "cuts_lp": st["n_cuts_added_lp"], "cuts_qp": st["n_cuts_added_qp"],
            "rounds_lp": st["n_cg_iterations_lp"], "rounds_qp": st["n_cg_iterations_qp"],
            "cert_s": t_cert, "cert_cpu_s": c_cert,
            "max_violation": max(viol, 0.0), "max_cons_increase": cons,
            "subsidy_pct": sum(e.values()) / vN * 100 if vN > 0 else 0.0,
            "mc_lanes": len(decomposer.mc_lanes),
            "max_active_lane": decomposer.max_lane_size,
        })
        prev = x
        if (t + 1) % 10 == 0 or t + 1 == n:
            print(f"  {a.inst} {a.order} t={t+1}/{n}: mech {mech_wall:.1f}s "
                  f"(shapley {t_shap:.1f}, solve {t_solve:.1f}) cert {t_cert:.1f}s "
                  f"cuts {st['n_cuts_added_lp']}+{st['n_cuts_added_qp']} "
                  f"viol {max(viol, 0.0):.1e} rss {peak_rss_mb():.0f} MB", flush=True)

    tw = time.perf_counter()
    _, final_width = min_fill_order(order, lane_scopes(v, order))
    width_s = time.perf_counter() - tw
    mech_wall = sum(s["mech_s"] for s in steps)
    per_arrival = sorted(s["mech_s"] for s in steps)
    rec = {
        "inst": a.inst, "n": n, "seed": seed, "order": a.order, "scenario": stats,
        "l_max": L_MAX, "mc_samples": MC_SAMPLES,
        "precompute_wall_s": pre_wall, "precompute_cpu_s": pre_cpu,
        "mechanism_wall_s": mech_wall,
        "mechanism_cpu_s": sum(s["mech_cpu_s"] for s in steps),
        "pipeline_wall_s": pre_wall + mech_wall,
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
        "final_mc_lanes": steps[-1]["mc_lanes"],
        "final_width": final_width, "width_s": width_s,
        "peak_rss_mb": peak_rss_mb(), "rss_div": RSS_DIV,
        "host_start": host_start, "host_end": host_info(),
        "timestamp": datetime.now().isoformat(), "argv": sys.argv,
        "steps": steps,
    }
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    with open(os.path.join(a.out, "runs", f"{a.inst}_{a.order}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(f"run {a.inst} {a.order}: load={pre_wall:.1f}s mech={mech_wall/60:.1f} min "
          f"(median/arrival {rec['per_arrival_median_s']:.1f}s, max "
          f"{rec['per_arrival_max_s']:.1f}s) cert={rec['certify_wall_s']/60:.1f} min "
          f"cuts={rec['cuts_total']} maxViol={rec['max_violation']:.2e} "
          f"maxConsInc={rec['max_cons_increase']:.2e} E*%={rec['final_subsidy_pct']:.2f} "
          f"width={final_width} mcLanes={rec['final_mc_lanes']} "
          f"rss={rec['peak_rss_mb']:.0f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("inst")
    b.add_argument("--out", required=True)
    b.add_argument("--workers", type=int, default=1)
    b.add_argument("--chunk", type=int, default=1 << 16)
    b.set_defaults(fn=build)
    r = sub.add_parser("run")
    r.add_argument("inst")
    r.add_argument("order", choices=["index", "random"])
    r.add_argument("--out", required=True)
    r.set_defaults(fn=run)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
