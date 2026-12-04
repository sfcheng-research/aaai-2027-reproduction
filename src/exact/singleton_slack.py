"""Measure singleton slack in the original allocations against exact standalone costs."""
import argparse
import json
import os
import sys

from src.paths import OUTPUT, RESULTS
from src.exact.exact_game_rerun import ExactCache, N, SEEDS, STRUCTS  # noqa: E402
from src.core.lazy_coalition import LazyCoalitionCache  # noqa: E402
from src.core.shapley_decomposed import ShapleyDecomposer  # noqa: E402
from src.scenarios.scenario_flexible import STRUCTURES  # noqa: E402
from src.experiments.exp11_ffd_audit import check_canaries  # noqa: E402


OUT = OUTPUT / "exact/singleton_slack.json"


def pct(a, b):
    return 100.0 * a / b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", default=RESULTS / "exact/exact_tables",
                        help="Directory of exact tables and allocation trajectories")
    args = parser.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    check_canaries()
    agents, steps = [], []
    for name in STRUCTS:
        label, gen, is_dense = STRUCTURES[name]
        for seed in SEEDS:
            fw, _ = gen(n=N, seed=seed)
            ffd = LazyCoalitionCache(fw, threads=1, solver="ffd")
            ffd.precompute_all()
            ex = ExactCache(fw)
            traj = json.load(open(f"{args.tables}/{name}_{seed}.json"))
            members = traj["members"]
            lanes_of = {a: [tl for tl, m in members.items() if a in m] for a in range(N)}
            shares = {a: any(len(members[tl]) > 1 for tl in lanes_of[a]) for a in range(N)}
            v_ffd = {a: ffd[frozenset({a})] for a in range(N)}
            v_ex = {a: ex[frozenset({a})] for a in range(N)}
            dec = ShapleyDecomposer(ffd, l_max=99)
            phi_t = [dict(dec.add_agent(t)) for t in range(N)]
            for a in range(N):
                agents.append({"struct": label, "seed": seed, "agent": a,
                               "v_ffd": v_ffd[a], "v_ex": v_ex[a],
                               "gap_pct": pct(v_ffd[a] - v_ex[a], v_ex[a]),
                               "shares_lane": shares[a], "n_lanes": len(lanes_of[a])})
            for t in range(N):
                for k, x in traj["x_ffd"][t].items():
                    a = int(k)
                    steps.append({"struct": label, "seed": seed, "t": t + 1, "agent": a,
                                  "x": x, "phi": phi_t[t][a],
                                  "v_ffd": v_ffd[a], "v_ex": v_ex[a]})
            print(f"{label:24s} seed {seed}: ilp={ex.n_ilp} pruned={ex.n_pruned}", flush=True)

    s = {}
    gaps = sorted((r for r in agents if r["gap_pct"] > 1e-9), key=lambda r: -r["gap_pct"])
    s["n_forwarder_instances"] = len(agents)
    s["n_with_gap"] = len(gaps)
    s["gap_pct_sorted"] = [round(r["gap_pct"], 3) for r in gaps]
    s["largest_gaps"] = gaps[:3]
    s["n_sharing_no_lane"] = sum(1 for r in agents if not r["shares_lane"])

    worst = gaps[0]
    key = (worst["struct"], worst["seed"], worst["agent"])
    s["worst_trajectory"] = [
        {"t": r["t"], "x": r["x"], "phi": r["phi"],
         "x_pct_exact_standalone": pct(r["x"], r["v_ex"]),
         "x_pct_ffd_standalone": pct(r["x"], r["v_ffd"])}
        for r in steps if (r["struct"], r["seed"], r["agent"]) == key]

    gsteps = [r for r in steps if r["v_ffd"] - r["v_ex"] > 1e-9]
    s["n_forwarder_steps_with_gap"] = len(gsteps)
    m = max(gsteps, key=lambda r: r["x"] / r["v_ex"])
    s["max_overcharge_pct_exact_standalone"] = pct(m["x"], m["v_ex"]) - 100.0
    s["max_overcharge_at"] = {k: m[k] for k in ("struct", "seed", "t", "agent")}
    mr = min(gsteps, key=lambda r: (r["v_ffd"] - r["x"]) / (r["v_ffd"] - r["v_ex"]))
    s["min_slack_over_gap"] = (mr["v_ffd"] - mr["x"]) / (mr["v_ffd"] - mr["v_ex"])
    s["min_slack_over_gap_at"] = {k: mr[k] for k in ("struct", "seed", "t", "agent")}
    s["min_slack_over_gap_by_struct"] = {}
    for lab in sorted(set(r["struct"] for r in gsteps)):
        g = [r for r in gsteps if r["struct"] == lab]
        s["min_slack_over_gap_by_struct"][lab] = min(
            (r["v_ffd"] - r["x"]) / (r["v_ffd"] - r["v_ex"]) for r in g)

    tight = [r for r in steps if r["v_ffd"] - r["x"] < 1e-6]
    s["n_steps_ir_tight"] = len(tight)
    s["ir_tight_at_t"] = sorted(set(r["t"] for r in tight))
    s["n_steps_ir_tight_with_gap"] = sum(1 for r in tight if r["v_ffd"] - r["v_ex"] > 1e-9)
    s["max_x_over_ffd_standalone_pct_after_t1"] = max(
        pct(r["x"], r["v_ffd"]) for r in steps if r["t"] > 1)

    close = [r for r in steps if r["t"] == N]

    def quant(vals):
        vals = sorted(vals)
        q = lambda p: vals[min(len(vals) - 1, int(p * len(vals)))]  # noqa: E731
        return {"min": vals[0], "p10": q(0.10), "median": q(0.5), "p90": q(0.9), "max": vals[-1]}

    s["closing_x_pct_ffd_standalone"] = quant(pct(r["x"], r["v_ffd"]) for r in close)
    s["closing_x_pct_exact_standalone"] = quant(pct(r["x"], r["v_ex"]) for r in close)
    s["closing_phi_pct_ffd_standalone"] = quant(pct(r["phi"], r["v_ffd"]) for r in close)
    s["closing_x_pct_exact_standalone_by_struct"] = {
        lab: quant(pct(r["x"], r["v_ex"]) for r in close if r["struct"] == lab)
        for lab in sorted(set(r["struct"] for r in close))}
    s["n_forwarder_steps"] = len(steps)

    json.dump({"summary": s, "agents": agents}, open(OUT, "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
