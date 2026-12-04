"""Replay the matched and arrival-order studies using the archived seeds and exact permutations."""
import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from src.core.cplex_env import import_cplex
from src.core.lazy_coalition import LazyCoalitionCache
from src.core.shapley_decomposed import ShapleyDecomposer
from src.experiments import exp3_v3 as order_driver, exp4_v3 as matched_driver
from src.scenarios.scenario_flexible import STRUCTURES, gen_realistic

from src.paths import ROOT, RESULTS
MATCHED = RESULTS / "exp4_v3_matched/results.json"
ORDERS = RESULTS / "exp3_v3/results.json"
CAPS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "DSFAP_CPLEX_THREADS")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp():
    return time.perf_counter(), time.process_time()


def elapsed(start):
    return time.perf_counter() - start[0], time.process_time() - start[1]


def write_record(path, data):
    temporary = path.with_suffix(f".{os.getpid()}.partial")
    temporary.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    temporary.replace(path)


class Stages:
    def __init__(self):
        self.walls = {}
        self.cpus = {}
        self.lp = self.qp = self.separation = self.separation_cpu = 0.0
        self.audit_wall = 0.0

    def timed(self, key, function):
        def measure(*args, **kwargs):
            start = stamp()
            result = function(*args, **kwargs)
            wall, cpu = elapsed(start)
            self.walls[key] = self.walls.get(key, 0.0) + wall
            self.cpus[key] = self.cpus.get(key, 0.0) + cpu
            return result
        return measure

    def observe(self, module, stack):
        solver = module.solve_subsidy_lexicographic_v2

        def measured_solve(*args, **kwargs):
            e, stats = solver(*args, **kwargs)
            self.lp += stats["lp_time"]
            self.qp += stats["qp_time"]
            self.separation += stats["separation_time"]
            self.separation_cpu += stats["separation_cpu_time"]
            return e, stats

        stack.enter_context(patch.object(module, "solve_subsidy_lexicographic_v2",
                                        self.timed("solve", measured_solve)))
        stack.enter_context(patch.object(ShapleyDecomposer, "add_agent",
                                        self.timed("shapley", ShapleyDecomposer.add_agent)))

    def summary(self):
        stages = ("tables", "shapley", "solve")
        return {
            "tables_s": self.walls.get("tables", 0.0), "shapley_s": self.walls["shapley"],
            "lp_s": self.lp, "qp_s": self.qp, "separation_s": self.separation,
            "separation_cpu_s": self.separation_cpu,
            "dsfap_wall_s": sum(self.walls.get(k, 0.0) for k in stages),
            "dsfap_cpu_s": sum(self.cpus.get(k, 0.0) for k in stages),
            "audit_s": self.audit_wall,
        }


def provenance(source):
    revision = None
    if (ROOT / ".git").exists() and shutil.which("git"):
        check = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD"],
                               capture_output=True, text=True)
        if check.returncode == 0:
            revision = check.stdout.strip()
    return {
        "hostname": socket.gethostname(), "python": platform.python_version(),
        "cplex": import_cplex().__version__, "cpu_count": os.cpu_count(),
        "thread_caps": {k: os.environ.get(k) for k in CAPS},
        "revision": revision,
        "runner_sha256": fingerprint(Path(__file__)), "input_sha256": fingerprint(source),
    }


def completed(path, signature):
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    if record.get("provenance") != signature:
        raise ValueError(f"{path} was produced with different inputs, code or hardware")
    return record["parity_ok"]


def replay_matched(job):
    name, seed, dest, signature = job
    dest = Path(dest)
    path = dest / f"matched_{name}_{seed}.json"
    if completed(path, signature):
        return True
    original = json.loads(MATCHED.read_text())["per_structure"][name]
    before = next(entry for entry in original if entry["seed"] == seed)
    timers = Stages()
    label, generator, dense = STRUCTURES[name]
    audit_calls = 0
    check = matched_driver._max_violation

    def measured_audit(*args, **kwargs):
        nonlocal audit_calls
        start = time.perf_counter()
        result = check(*args, **kwargs)
        if matched_driver.MECHS[audit_calls % len(matched_driver.MECHS)] == "dsfap":
            timers.audit_wall += time.perf_counter() - start
        audit_calls += 1
        return result

    start = stamp()
    with ExitStack() as stack:
        timers.observe(matched_driver, stack)
        for owner, key in [(LazyCoalitionCache, "__init__"), (LazyCoalitionCache, "precompute_all"),
                           (matched_driver, "_sep_state")]:
            stack.enter_context(patch.object(owner, key, timers.timed("tables", getattr(owner, key))))
        stack.enter_context(patch.object(matched_driver, "_max_violation", measured_audit))
        for key in ("solve_fairest_core_dp", "solve_static_cos_dp"):
            stack.enter_context(patch.object(matched_driver, key, timers.timed(key, getattr(matched_driver,key))))
        _, now = matched_driver.run_cell(name, label, generator, dense, 30, seed)
    wall, cpu = elapsed(start)
    errors = {}
    checks = {"final_l2": 0.005, "max_stab_pct": 0.00005, "final_subsidy_pct": 0.00001,
              "n_cons_violations": 0}
    failures = []
    for mech, values in before["mechanisms"].items():
        errors[mech] = {}
        for key, tolerance in checks.items():
            difference = abs(values[key] - now["mechanisms"][mech][key])
            errors[mech][key] = difference
            if difference > tolerance:
                failures.append(f"{mech}.{key}")
    if now["fc_final_reason"] != before["fc_final_reason"]:
        failures.append("final core status")
    write_record(path, {"family":"matched", "structure":name, "seed":seed, "n":30,
                        "order":list(range(30)), "provenance":signature, **timers.summary(),
                        "comparison_wall_s":wall, "comparison_cpu_s":cpu,
                        "fairest_core_wall_s":timers.walls["solve_fairest_core_dp"],
                        "static_cos_wall_s":timers.walls["solve_static_cos_dp"],
                        "comparison_errors":errors, "parity_ok":not failures,"differences":failures})
    return not failures


def replay_orders(dest, signature, smoke):
    source = json.loads(ORDERS.read_text())
    results = source["results"]
    cases = [("large_first",results["large_first"]),("small_first",results["small_first"])]
    cases.extend((f"random_{i:02d}",entry) for i,entry in enumerate(results["random"]["trials"],1))
    if smoke:
        cases = cases[:1]
    cases = [(name, entry) for name,entry in cases if not completed(dest/f"order_{name}.json",signature)]
    if not cases:
        return True
    n,seed = source["n_forwarders"],source["seed"]
    forwarders,roles = gen_realistic(n=n,seed=seed)
    start = stamp()
    cache = LazyCoalitionCache(forwarders,threads=1,solver="ffd")
    cache.precompute_all()
    build_wall,build_cpu = elapsed(start)
    all_ok = True
    for name, before in cases:
        timers = Stages()
        with ExitStack() as stack:
            timers.observe(order_driver, stack)
            steps,_ = order_driver.run_dsfap(forwarders,before["order"],roles,cache,1)
        allocation_gap = max(abs(value - old["allocations"][str(agent)])
                             for step,old in zip(steps,before["steps"],strict=True)
                             for agent,value in step["allocations"].items())
        subsidy_gap = max(abs(x["subsidy_pct"]-y["subsidy_pct"]) for x,y in zip(steps,before["steps"],strict=True))
        start_audit = time.perf_counter()
        from src.core.separation_dp import separate_violation_dp
        worst = max(separate_violation_dp(list(s["allocations"]),s["allocations"],cache)[0] for s in steps)
        increase = max((x["allocations"][i]-v for x,y in zip(steps[1:],steps) for i,v in y["allocations"].items()),default=0)
        timers.audit_wall = time.perf_counter()-start_audit
        # One instance build serves all 22 orders. Record the cold-start equivalent
        # on each row, with an explicit shared build identifier.
        timers.walls["tables"],timers.cpus["tables"] = build_wall,build_cpu
        ok = allocation_gap <= 0.001 and subsidy_gap <= 0.00001 and worst <= 0.001 and increase <= 0.00001
        write_record(dest/f"order_{name}.json",{"family":"order","name":name,"seed":seed,"n":n,
                   "order":before["order"],"shared_build":"realistic_seed42","provenance":signature,
                   **timers.summary(), "max_charge_difference":allocation_gap,
                   "max_subsidy_share_difference_pp":subsidy_gap, "max_violation":worst,
                   "max_charge_increase":increase,"parity_ok":ok})
        all_ok &= ok
    return all_ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if any(os.environ.get(k) != "1" for k in CAPS):
        parser.error("set all CPLEX, OpenMP, MKL and OpenBLAS thread caps to 1")
    if os.environ.get("DSFAP_SEP","dp").lower() != "dp":
        parser.error("the archived experiments use dynamic-program separation")
    args.out.mkdir(parents=True,exist_ok=True)
    cells=json.loads(MATCHED.read_text())["selection"]
    signature=provenance(MATCHED)
    jobs=[(name,seed,str(args.out),signature) for name,v in sorted(cells.items(),reverse=True)
          for seed in v["selected_seeds"]]
    if args.smoke:
        jobs=[job for job in jobs if job[:2]==("B_fragmented",42)]
    with ProcessPoolExecutor(max_workers=min(args.workers,len(jobs))) as pool:
        matches=pool.map(replay_matched,jobs)
        order_ok=replay_orders(args.out,provenance(ORDERS),args.smoke)
        matched_ok=all(list(matches))
    if not (matched_ok and order_ok):
        raise SystemExit("Completed with parity differences; inspect output before publication.")


if __name__=="__main__":
    main()
