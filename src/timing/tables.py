"""Reduce the five measurement series into the printed stage times."""

import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from statistics import mean

from src.paths import RESULTS

LABEL = {"A_top_heavy": "Conc.", "B_fragmented": "Frag.", "C_homogeneous": "Hom."}


@dataclass(frozen=True)
class Run:
    family: str
    case: str
    n: int
    seed: int
    order: str
    tables: float
    shapley: float
    opt: float
    sep: float
    wall: float
    cpu: float
    audit: float


def read(path):
    return json.loads(path.read_text())


def archived(timing=None):
    timing = RESULTS / "timing" if timing is None else Path(timing)
    runs = []
    for f in sorted((timing / "market").glob("*.json")):
        for c in read(f)["cells"]:
            steps = c["steps"]
            runs.append(
                Run(
                    "market",
                    LABEL[c["structure"]],
                    c["n"],
                    c["seed"],
                    "index",
                    c["t_cache_init"] + sum(s["t_build"] for s in steps),
                    sum(s["t_shapley"] for s in steps),
                    sum(s["t_lp"] + s["t_qp"] for s in steps),
                    sum(s["t_ve_lp"] + s["t_ve_qp"] for s in steps),
                    c["t_run_wall"],
                    c["t_run_cpu"],
                    c["t_audit_wall"],
                )
            )
    for f in sorted((timing / "sparse").glob("*.json")):
        for c in read(f)["runs"]:
            runs.append(
                Run(
                    "sparse",
                    "Sparse",
                    c["n"],
                    c["seed"],
                    c["order"],
                    c["precompute_wall_s"],
                    c["shapley_total_s"],
                    c["lp_total_s"] + c["qp_total_s"],
                    c["sep_total_s"],
                    c["pipeline_wall_s"],
                    c["pipeline_cpu_s"],
                    c["certify_wall_s"],
                )
            )
    for f in sorted((timing / "wide/runs").glob("*.json")):
        c = read(f)
        build = read(timing / "wide/build" / (c["inst"] + ".json"))["build"]
        runs.append(
            Run(
                "wide",
                "Hom." if c["inst"].startswith("homog") else "Sparse",
                c["n"],
                c["seed"],
                c["order"],
                build["wall_s"],
                c["shapley_total_s"],
                c["lp_total_s"] + c["qp_total_s"],
                c["sep_total_s"],
                build["wall_s"] + c["mechanism_wall_s"],
                build.get("build_cpu_s", build["children_cpu_s"])
                + c["mechanism_cpu_s"],
                c["certify_wall_s"],
            )
        )
    counts = [
        sum(r.family == family for r in runs) for family in ("market", "sparse", "wide")
    ]
    if counts != [40, 92, 9]:
        raise ValueError(f"Incomplete timing archive: {counts}")
    return runs


def replays(timing=None):
    timing = RESULTS / "timing" if timing is None else Path(timing)
    results = []
    for f in sorted((timing / "replay").glob("*.json")):
        c = read(f)
        if not c["parity_ok"]:
            raise ValueError(f"Unverified replay: {f}")
        if c["family"] == "matched":
            case, order = LABEL[c["structure"]], "index"
        else:
            case, order = (
                "Realistic",
                c["name"].replace("random_", "R").replace("_first", " first"),
            )
        results.append(
            Run(
                c["family"],
                case,
                c["n"],
                c["seed"],
                order,
                c["tables_s"],
                c["shapley_s"],
                c["lp_s"] + c["qp_s"],
                c["separation_s"],
                c["dsfap_wall_s"],
                c["dsfap_cpu_s"],
                c["audit_s"],
            )
        )
    counts = [
        sum(r.family == family for r in results) for family in ("matched", "order")
    ]
    if counts != [30, 22]:
        raise ValueError(
            f"Expected 30 matched and 22 arrival-order replays, found {counts}"
        )
    return results


def number(value, fixed=False):
    if not fixed and value >= 10000:
        return f"{value:,.0f}"
    if not fixed and value >= 100:
        return f"{value:.1f}"
    if 0 < value < 0.005:
        return r"$<0.01$"
    return f"{value:.2f}"


def headline(runs):
    specs = [
        ("market", "Conc.", 30, "s", 1),
        ("market", "Frag.", 30, "s", 1),
        ("market", "Hom.", 30, "min", 60),
        ("sparse", "Sparse", 1280, "min", 60),
        ("wide", "Sparse", 300, "h", 3600),
    ]
    lines = []
    for family, case, n, unit, scale in specs:
        subset = [r for r in runs if (r.family, r.case, r.n) == (family, case, n)]
        row = [f"{case} {n:,} ({unit})"]
        row.extend(
            number(mean(getattr(r, key) for r in subset) / scale, True)
            for key in ("tables", "shapley", "opt", "sep", "wall")
        )
        lines.append(" & ".join(row) + r" \\")
    return "\n".join(lines)


def detail(runs):
    titles = {
        "market": "Market-structure runs",
        "sparse": r"Sparse-network runs ($L\le10$)",
        "wide": r"Wide-lane runs ($L=28$)",
        "matched": "Matched Table 1 runs",
        "order": "Arrival-order runs (R01--R20 index the saved random permutations)",
    }
    out = []
    for family, title in titles.items():
        rows = sorted(
            (r for r in runs if r.family == family),
            key=lambda r: (r.n, r.case, r.seed, r.order.startswith("R"), r.order),
        )
        # Keep all seeds and orders at each size together on a printed panel.
        blocks = [[]]
        for _, size_group in groupby(rows, key=lambda r: r.n):
            group = list(size_group)
            if blocks[-1] and len(blocks[-1]) + len(group) > 40:
                blocks.append([])
            blocks[-1].extend(group)
        for i, block in enumerate(blocks):
            part = f", part {i + 1} of {len(blocks)}" if len(blocks) > 1 else ""
            out.extend(
                [
                    r"\begin{table*}[tp]",
                    r"\centering\footnotesize",
                    rf"\caption{{{title}{part}. All times are in seconds.}}",
                    rf"\label{{tab:times-{family}-{i + 1}}}",
                    r"\begin{tabular}{lrrlrrrrrrr}\toprule",
                    r"Market & $n$ & Seed & Order & Tables & Shapley & LP/QP & Separation & Wall & CPU & Audit \\ \midrule",
                ]
            )
            for r in block:
                cells = [r.case, str(r.n), str(r.seed), r.order]
                cells.extend(
                    number(getattr(r, k))
                    for k in ("tables", "shapley", "opt", "sep", "wall", "cpu", "audit")
                )
                out.append(" & ".join(cells) + r" \\")
            out.extend([r"\bottomrule\end{tabular}", r"\end{table*}", ""])
    return "\n".join(out).rstrip()
