"""Generate and verify the reported results from a standalone release checkout."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from src.paths import ROOT, RESULTS, OUTPUT


def baseline_table(results):
    from src.experiments.exp4_select_matched import aggregate, qualifies, latex_rows
    from src.scenarios.scenario_flexible import STRUCTURES

    sweep = json.loads((results / "exp4_v3/results_n30_sweep_merged.json").read_text())
    manifest = json.loads((ROOT / "dataset_release/cases.json").read_text())[
        "baseline_screen"
    ]
    blocks = []
    for name, spec in manifest.items():
        records = sorted(sweep["per_structure"][name], key=lambda c: c["seed"])
        eligible = [r for r in records if qualifies(r)]
        chosen = eligible[:10]
        if (
            len(records) != spec["completed"]
            or len(eligible) != spec["qualified"]
            or [r["seed"] for r in chosen] != spec["matched_seeds"]
        ):
            raise ValueError(f"Final-core selection does not match for {name}")
        stats = aggregate(chosen, STRUCTURES[name][0])
        blocks.append("\n".join(latex_rows(name, stats, len(chosen))))
    return (
        r"\begin{table}"
        + "\n"
        + r"\caption{Matched baseline comparison at $n=30$.}"
        + "\n"
        + r"\label{tab:baselines}"
        + "\n"
        + r"\begin{tabular}{llccc}"
        + "\n"
        + "Struct. & Mechanism & $\\ell_2$ & maxStab\\% & \\#Cons. \\\\\n\\midrule\n"
        + "\n\\midrule\n".join(blocks)
        + "\n"
        + r"\bottomrule"
        + "\n"
        + r"\end{tabular}"
        + "\n"
        + r"\end{table}"
        + "\n"
    )


def normalized_rows(text, pattern):
    return [
        re.sub(r"\s+", " ", l.strip())
        for l in text.splitlines()
        if re.match(pattern, l.strip())
    ]


def write_tables(results, destination):
    from src.experiments.verify_table1 import parse_table

    destination.mkdir(parents=True, exist_ok=True)
    t1 = destination / "table1.tex"
    t1.write_text(baseline_table(results))
    expected = RESULTS / "paper_tables"
    if (
        parse_table(t1) != parse_table(expected / "table1.tex")
        or len(parse_table(t1)) != 15
    ):
        raise ValueError("Table 1 does not reproduce all 15 rows and 45 cells")
    print("Table 1 matches all 45 printed cells.")
    write_timings(results / "timing", destination)


def write_timings(timing_root, destination):
    from src.timing import tables

    destination.mkdir(parents=True, exist_ok=True)
    expected = RESULTS / "paper_tables"
    archive = tables.archived(timing_root)
    runs = archive + tables.replays(timing_root)
    if len({(r.family, r.case, r.n, r.seed, r.order) for r in runs}) != 193:
        raise ValueError("Missing or duplicated run identity")
    main_rows = tables.headline(archive)
    generated_table2 = (
        r"\begin{tabular}{lrrrrr}"
        + "\n"
        + r"Case (unit) & Tables & Shapley & LP/QP & Separation & Wall \\"
        + "\n"
        + main_rows
        + "\n"
        + r"\end{tabular}"
        + "\n"
    )
    (destination / "table2.tex").write_text(generated_table2)
    appendix = tables.detail(runs)
    (destination / "appendix_f.tex").write_text(appendix + "\n")
    for text, file, pattern, count in [
        (main_rows, "table2.tex", r"^(Conc\.|Frag\.|Hom\.|Sparse)\s+[\d,]+ ", 5),
        (
            appendix,
            "appendix_f.tex",
            r"^(?:Conc\.|Frag\.|Hom\.|Sparse|Realistic) & ",
            193,
        ),
    ]:
        rows = normalized_rows(text, pattern)
        if len(rows) != count:
            raise ValueError(
                f"{file}: expected {count} numerical rows, found {len(rows)}"
            )
        if timing_root.resolve() == (
            RESULTS / "timing"
        ).resolve() and rows != normalized_rows((expected / file).read_text(), pattern):
            raise ValueError(f"{file}: archived reduction differs from printed values")
    with (destination / "per_run_seconds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(runs[0])))
        writer.writeheader()
        writer.writerows(asdict(r) for r in runs)
    print(f"Wrote Table 2, Appendix F and {len(runs)} per-run rows to {destination}")


def checksums():
    manifest = ROOT / "results_release/SHA256SUMS"
    expected_files = set()
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in expected_files:
            raise ValueError(f"Duplicate manifest entry {name}")
        p = ROOT / name
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"File fingerprint differs: {name}")
        expected_files.add(name)
    print(f"Verified {len(expected_files)} reference and input file hashes.")


def verify():
    from src.summaries import summarize
    from src.exact.verify_certificates import certify
    from src.widths import compute

    checksums()
    compute()
    write_tables(RESULTS, OUTPUT / "tables")
    stats = summarize()
    if {
        k: (v["overcharged_steps"], v["steps"])
        for k, v in stats["capped_shapley"].items()
    } != {
        "A_top_heavy": (208, 300),
        "B_fragmented": (64, 300),
        "C_homogeneous": (93, 300),
    }:
        raise ValueError("Capped-Shapley result differs")
    order = stats["arrival_order"]
    observed = [
        order["large_first_pct"],
        order["small_first_pct"],
        order["random_mean_pct"],
        order["random_sd_pct"],
        order["largest_early_to_late_mean_gain_pct"],
    ]
    if [round(x, 2) for x in observed] != [2.65, 5.52, 3.12, 0.93, 1.09]:
        raise ValueError(f"Arrival-order statistics differ: {observed}")
    if [round(order["mean_agent_cv_pct"][k], 2) for k in ("Large", "Mid", "Small")] != [
        6.14,
        2.23,
        1.28,
    ]:
        raise ValueError("Arrival-order CV differs")
    stats["relative_certificates"] = certify()
    if (
        round(stats["relative_certificates"]["largest_ffd_overcharge_pct"], 5)
        != 0.56007
        or round(stats["relative_certificates"]["largest_closing_change_pp"], 5)
        != 0.13634
    ):
        raise ValueError("Exact-game result differs")
    path = OUTPUT / "summary.json"
    path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print(
        "600 arrivals and 9,300 singleton charges checked against the saved exact tables."
    )
    print(
        f"Market, arrival-order, caching, capped-Shapley and packing summaries: {path}"
    )


def figures(results):
    env = dict(os.environ)
    env.setdefault("MPLCONFIGDIR", str(OUTPUT / ".mplconfig"))
    for module in ("numerical", "schematic"):
        command = [sys.executable, "-m", "src.plots." + module]
        if module == "numerical":
            command += ["--results", str(results)]
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    print(f"Four PDF figures written to {OUTPUT / 'figures'}")


def environment(require_solver):
    from importlib.metadata import version

    print(f"Python {sys.version.split()[0]}")
    for name in ("numpy", "scipy", "matplotlib", "networkx", "pulp"):
        print(name, version(name))
    if require_solver:
        from src.core.cplex_env import import_cplex

        cplex = import_cplex()
        problem = cplex.Cplex()
        for setter in (
            problem.set_log_stream,
            problem.set_results_stream,
            problem.set_warning_stream,
            problem.set_error_stream,
        ):
            setter(None)
        n = 1500
        problem.variables.add(obj=[1.0] * n, lb=[0.0] * n)
        problem.linear_constraints.add(
            lin_expr=[cplex.SparsePair(list(range(n)), [1.0] * n)],
            senses=["G"],
            rhs=[1.0],
        )
        problem.solve()
        if abs(problem.solution.get_objective_value() - 1) > 1e-8:
            raise ValueError("CPLEX edition check did not reach the expected optimum")
        print("CPLEX", cplex.__version__, "solved the 1,500-variable probe.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "verify", help="Rebuild the printed numbers and certify the saved allocations"
    )
    for name in ("tables", "figures"):
        cmd = commands.add_parser(name, help=f"Generate the paper's {name}")
        cmd.add_argument("--results", type=Path, default=RESULTS)
    cmd = commands.add_parser(
        "timings", help="Reduce a full timing tree independently of the baseline sweep"
    )
    cmd.add_argument("--input", type=Path, default=RESULTS / "timing")
    cmd = commands.add_parser(
        "environment", help="Check Python dependencies and optionally the CPLEX edition"
    )
    cmd.add_argument("--solver", action="store_true")
    args = cli.parse_args()
    if args.command == "verify":
        verify()
    elif args.command == "tables":
        write_tables(args.results.resolve(), OUTPUT / "tables")
    elif args.command == "timings":
        write_timings(args.input.resolve(), OUTPUT / "tables")
    elif args.command == "figures":
        figures(args.results.resolve())
    else:
        environment(args.solver)


if __name__ == "__main__":
    main()
