"""Run a complete published timing family using the released experiment manifest."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.paths import ROOT, OUTPUT


def invoke(module, *arguments):
    command = [sys.executable, "-m", "src.timing." + module, *map(str, arguments)]
    env = dict(os.environ)
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "DSFAP_CPLEX_THREADS",
    ):
        env[var] = "1"
    env["DSFAP_SEP"] = "dp"
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def recorded(path, predicate):
    if not path.is_file():
        return False
    try:
        return predicate(json.loads(path.read_text()))
    except (ValueError, KeyError, TypeError, IndexError):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("market", "sparse", "wide", "replay"))
    p.add_argument("--out", type=Path, default=OUTPUT / "timing")
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Independent cases for market, sparse or replay",
    )
    p.add_argument(
        "--build-workers", type=int, help="Parallel workers per wide-lane build"
    )
    a = p.parse_args()
    if a.workers < 1 or (a.build_workers is not None and a.build_workers < 1):
        p.error("Worker counts must be positive")
    corpus = json.loads((ROOT / "dataset_release/cases.json").read_text())
    target = a.out.resolve() / a.family
    target.mkdir(parents=True, exist_ok=True)
    if a.family == "market":
        seeds = corpus["market_seeds"]
        studies = [(s, corpus["market_n"], seeds) for s in corpus["baseline_screen"]]
        extra = corpus["additional_market_timing"]
        studies.append((extra["structure"], extra["n"], extra["seeds"]))
        for name, n, seeds in studies:
            dest = target / f"x1_{name}_n{n}.json"

            def complete(d):
                return [
                    (c["structure"], c["n"], c["seed"])
                    for c in d["cells"]
                    if "error" not in c
                ] == [(name, n, s) for s in seeds]

            if not recorded(dest, complete):
                invoke("market", dest, name, seeds[0], len(seeds), a.workers, n)
                if not recorded(dest, complete):
                    raise RuntimeError(f"Incomplete output: {dest}")
    elif a.family == "sparse":
        jobs = [
            (spec["n"], s, o)
            for spec in corpus["sparse_scaling"]
            for s in spec["seeds"]
            for o in spec["orders"]
        ]

        def run(job):
            n, seed, order = job
            dest = target / f"e2e_n{n}_s{seed}_{order}.json"

            def complete(d):
                rs = d["runs"]
                return (
                    len(rs) == 1
                    and (rs[0]["n"], rs[0]["seed"], rs[0]["order"]) == job
                    and len(rs[0]["steps"]) == n
                )

            if not recorded(dest, complete):
                invoke("sparse", target, n, "--seeds", seed, "--orders", order)
                if not recorded(dest, complete):
                    raise RuntimeError(f"Incomplete output: {dest}")

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(run, jobs))
    elif a.family == "wide":
        for spec in corpus["wide_scaling"]:
            inst = spec["instance"]
            build = target / "build" / (inst + ".json")
            pending = []
            for order in spec["orders"]:
                record = target / "runs" / f"{inst}_{order}.json"
                if not recorded(
                    record,
                    lambda d: (
                        d["inst"] == inst
                        and d["order"] == order
                        and len(d["steps"]) == spec["n"]
                    ),
                ):
                    pending.append(order)
            build_record_ok = recorded(
                build, lambda d: d["inst"] == inst and d["build"]["entries"] > 0
            )
            if build_record_ok and not pending:
                continue  # Valid finished runs no longer require the stored dense arrays.

            def complete_build(d):
                files = (target / "tables" / inst).glob("*.npy")
                return (
                    d["inst"] == inst and len(list(files)) == d["scenario"]["n_lanes"]
                )

            if not recorded(build, complete_build):
                workers = a.build_workers or min(
                    os.cpu_count() or 1, spec["build_workers"]
                )
                invoke("wide", "build", inst, "--out", target, "--workers", workers)
            for order in pending:
                invoke("wide", "run", inst, order, "--out", target)
    else:
        invoke("replay", "--out", target, "--workers", a.workers)


if __name__ == "__main__":
    main()
