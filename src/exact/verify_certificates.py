"""Verify the archived FFD and exact allocations directly against exact lane tables.

Solving for new allocations requires CPLEX. Checking the supplied allocation
trajectories uses integer-indexed cost tables and exact variable elimination.
"""

import json
import math

import numpy as np

from src.core.lazy_coalition import LazyCoalitionCache
from src.core.separation_dp import build_lane_factors, min_fill_order
from src.exact.exact_ratio_check import max_ratio
from src.paths import RESULTS
from src.scenarios.scenario_flexible import STRUCTURES


def certify(root=RESULTS):
    directory = root / "exact"
    reference = json.loads((directory / "exact_ratio_check.json").read_text())
    paired = json.loads((directory / "exact_game_rerun.json").read_text())
    pairs = {(c["structure"], c["seed"]): c for c in paired["cells"]}
    seen = set()
    stats = {
        "arrivals": 0,
        "singleton_checks": 0,
        "largest_ffd_overcharge_pct": 0.0,
        "largest_exact_residual_pct": 0.0,
        "largest_closing_change_pp": 0.0,
    }
    for record in reference["cells"]:
        key = (record["structure"], record["seed"])
        if key in seen:
            raise ValueError(f"Duplicate exact-game instance {key}")
        seen.add(key)
        name, seed = key
        forwarders, _ = STRUCTURES[name][1](n=30, seed=seed)
        c = LazyCoalitionCache(forwarders, threads=1, solver="ffd")
        base = directory / "exact_tables" / f"{name}_{seed}"
        traj = json.loads(base.with_suffix(".json").read_text())
        if c._tl_members != traj["members"]:
            raise ValueError(f"Lane ordering changed: {key}")
        with np.load(base.with_suffix(".npz"), allow_pickle=False) as tables:
            for lane in c.lanes:
                values = tables[lane]
                if (
                    values.shape != c._tl_costs[lane].shape
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(f"Incomplete exact table: {key} {lane}")
                c._tl_costs[lane] = values
        for ix, (ffd, exact, saved) in enumerate(
            zip(traj["x_ffd"], traj["x_exact"], record["steps"], strict=True)
        ):
            agents = list(range(ix + 1))
            charges = [{int(k): v for k, v in x.items()} for x in (ffd, exact)]
            lf, scopes = build_lane_factors(agents, c)
            order, _ = min_fill_order(agents, scopes)
            for x, field in zip(
                charges, ("ffd_overcharge_pct", "exact_overcharge_pct"), strict=True
            ):
                ratio, _, _ = max_ratio(agents, x, c, lf, order)
                pct = 100 * (ratio - 1)
                if not math.isclose(pct, saved[field], rel_tol=1e-6, abs_tol=1e-6):
                    raise ValueError(
                        f"Relative certificate differs at {key}, t={ix + 1}, {field}"
                    )
                stat = (
                    "largest_ffd_overcharge_pct"
                    if field.startswith("ffd")
                    else "largest_exact_residual_pct"
                )
                stats[stat] = max(stats[stat], pct)
            for i in agents:
                if charges[0][i] > c[frozenset([i])] + 1e-5:
                    raise ValueError(
                        f"Exact standalone cost exceeded at {key}, t={ix + 1}"
                    )
                stats["singleton_checks"] += 1
            stats["arrivals"] += 1
        p = pairs[key]
        for game in ("ffd", "exact"):
            v = p[game + "_final_vN"]
            if game == "exact" and not math.isclose(
                v, c[frozenset(range(30))], abs_tol=1e-7
            ):
                raise ValueError(f"Grand cost differs for {key}")
            share = 100 * (v - sum(traj["x_" + game][-1].values())) / v
            if not math.isclose(share, p[game + "_final_sub_pct"], abs_tol=1e-8):
                raise ValueError(f"Closing share differs for {key} ({game})")
        change = abs(p["ffd_final_sub_pct"] - p["exact_final_sub_pct"])
        stats["largest_closing_change_pp"] = max(
            stats["largest_closing_change_pp"], change
        )
    if (
        seen != set(pairs)
        or len(seen) != 20
        or stats["arrivals"] != 600
        or stats["singleton_checks"] != 9300
    ):
        raise ValueError("Incomplete set of published certification trajectories")
    return stats


if __name__ == "__main__":
    print(json.dumps(certify(), indent=2))
