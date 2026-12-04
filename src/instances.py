"""Export a complete synthetic instance and arrival order as JSON."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

from src.core.ffcp_solver import CAPACITY
from src.paths import ROOT, OUTPUT
from src.scenarios.scenario_flexible import STRUCTURES, gen_realistic
from src.scenarios.scenario_scalable import generate_scenario


def instance(family, n, seed, order, lane_cap):
    if n < 1:
        raise ValueError("n must be positive")
    if family == "sparse":
        forwarders = generate_scenario(n=n, seed=seed, mode="sparse", max_lane=lane_cap)
        roles = {}
    elif family == "realistic":
        forwarders, roles = gen_realistic(n=n, seed=seed)
    else:
        forwarders, roles = STRUCTURES[family][1](n=n, seed=seed)
    perm = list(range(n))
    if order == "random":
        random.Random(seed).shuffle(perm)
    elif order != "index":
        config = json.loads((ROOT / "dataset_release/cases.json").read_text())[
            "arrival_study"
        ]
        if family != "realistic" or (n, seed) != (config["n"], config["seed"]):
            raise ValueError(
                "Saved arrival orders belong to the realistic n=30, seed=42 instance"
            )
        orders = {c["id"]: c["agents"] for c in config["orders"]}
        if order not in orders:
            raise ValueError(f"Unknown saved order {order}")
        perm = orders[order]
    return {
        "family": family,
        "seed": seed,
        "n": n,
        "capacity_cbm": CAPACITY,
        "arrival_order": perm,
        "roles": roles,
        "forwarders": [{"id": i, **asdict(f)} for i, f in enumerate(forwarders)],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("family", choices=[*STRUCTURES, "realistic", "sparse"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lane-cap", type=int, default=10)
    ap.add_argument(
        "--order",
        default="index",
        help="index, random, or one of the 22 saved arrival-study IDs",
    )
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    data = instance(a.family, a.n, a.seed, a.order, a.lane_cap)
    filename = f"{a.family}_n{a.n}_s{a.seed}_{a.order}.json"
    target = a.out or OUTPUT / "instances" / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(target)


if __name__ == "__main__":
    main()
