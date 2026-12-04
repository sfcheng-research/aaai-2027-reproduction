"""Compute the manuscript's statistics from the individual recorded runs."""

import json
from statistics import mean, median, pstdev

from src.paths import RESULTS


def summarize(results=RESULTS):
    def load(experiment):
        return json.loads((results / experiment / "results.json").read_text())

    market = {}
    for name, cells in load("exp2_v3")["per_structure"].items():
        shares = [c["final_subsidy_pct"] for c in cells]
        savings = [c["final_saving_pct"] for c in cells]
        cents = []
        for cell in cells:
            last = cell["steps"][-1]
            s = last["saving_pct"] / 100
            cents.append(100 * last["total_subsidy"] / (last["v_Nt"] * s / (1 - s)))
        market[name] = {
            "mean_subsidy_pct": mean(shares),
            "sd_subsidy_pct": pstdev(shares),
            "max_subsidy_pct": max(shares),
            "mean_saving_pct": mean(savings),
            "mean_subsidy_cents_per_dollar_saved": mean(cents),
        }
    study = load("exp3_v3")
    d = study["results"]
    trials = d["random"]["trials"]
    ordered = [d["large_first"], d["small_first"], *trials]
    roles = study["roles"]
    by_role = {}
    gains = []
    for i in range(study["n_forwarders"]):
        obs = [
            (r["order"].index(i), r["steps"][-1]["allocations"][str(i)])
            for r in ordered
        ]
        costs = [x for _, x in obs]
        by_role.setdefault(roles[str(i)], []).append(100 * pstdev(costs) / mean(costs))
        n = study["n_forwarders"]
        early = [x for pos, x in obs if pos < n / 3]
        late = [x for pos, x in obs if pos >= 2 * n / 3]
        if not early or not late:
            mid = median(pos for pos, _ in obs)
            early = [x for pos, x in obs if pos <= mid]
            late = [x for pos, x in obs if pos > mid]
        gains.append(
            100 * (mean(early) - mean(late)) / mean(early)
            if early and late and mean(early) > 0
            else 0
        )
    arrival = {
        "large_first_pct": d["large_first"]["final_subsidy_pct"],
        "small_first_pct": d["small_first"]["final_subsidy_pct"],
        "random_mean_pct": mean(r["final_subsidy_pct"] for r in trials),
        "random_sd_pct": pstdev(r["final_subsidy_pct"] for r in trials),
        "mean_agent_cv_pct": {k: mean(v) for k, v in by_role.items()},
        "largest_early_to_late_mean_gain_pct": max(gains),
    }
    capped = {}
    for f in sorted((results / "timing/market").glob("*.json")):
        for c in json.loads(f.read_text())["cells"]:
            if c["n"] != 30:
                continue
            row = capped.setdefault(
                c["structure"], {"overcharged_steps": 0, "steps": 0}
            )
            row["overcharged_steps"] += sum(not s["cc_ok"] for s in c["steps"])
            row["steps"] += len(c["steps"])
    audit = load("exp11_ffd_audit")["per_cell"]
    lanes = [lane for cell in audit for lane in cell["lanes"]]
    tested = sum(sum(l["bin_excess"].values()) for l in lanes)
    optimal = sum(l["bin_excess"].get("0", 0) for l in lanes)
    gap = {
        "lane_packing_evaluations": tested,
        "optimal_bin_counts": optimal,
        "optimal_lane_evaluations_pct": 100 * optimal / tested,
        "mean_sampled_coalition_gap_pct": mean(
            c["coalition_gap_pct_mean"]
            for c in audit
            if c["coalition_gap_pct_mean"] is not None
        ),
        "max_sampled_coalition_gap_pct": max(
            c["coalition_gap_pct_max"]
            for c in audit
            if c["coalition_gap_pct_max"] is not None
        ),
        "max_grand_gap_pct": max(c["grand_cost_gap_pct"] for c in audit),
        "max_shapley_gap_pct": max(
            c["shapley_gap_pct_max"]
            for c in audit
            if c["shapley_gap_pct_max"] is not None
        ),
    }
    return {
        "closing_market_statistics": market,
        "arrival_order": arrival,
        "capped_shapley": capped,
        "old_packing_audit": gap,
        "caching": load("exp1_caching_v2")["aggregate_totals"],
    }


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
