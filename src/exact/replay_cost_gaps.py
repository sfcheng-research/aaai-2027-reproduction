"""Reconstruct each of the 260,000 sampled coalition costs and verify their recorded mean and maximum."""
import json
import random
from pathlib import Path

import numpy as np

from src.core.lazy_coalition import LazyCoalitionCache
from src.experiments.exp11_ffd_audit import COAL_SAMPLE, N
from src.scenarios.scenario_flexible import STRUCTURES

from src.paths import RESULTS

TABLES = RESULTS / "exact/exact_tables"
ARCHIVE = RESULTS / "exp11_ffd_audit/results.json"


def sample_masks(seed):
    rng = random.Random(1000 + seed)
    # exp11 starts with the full coalition, all singletons and all proper
    # arrival prefixes. The same singleton may therefore occur twice.
    masks = [(1 << N) - 1] + [1 << i for i in range(N)] + [(1 << k) - 1 for k in range(1,N)]
    for _ in range(COAL_SAMPLE - len(masks)):
        masks.append(sum(1 << i for i in range(N) if rng.random() < 0.5))
    return np.array(masks), np.array([m.bit_count() for m in masks])


def audit(record):
    name, seed = record["structure"], record["seed"]
    fw, _ = STRUCTURES[name][1](n=N, seed=seed)
    ffd = LazyCoalitionCache(fw, threads=1, solver="ffd")
    ffd.precompute_all()
    prefix = f"{name}_{seed}"
    members = json.loads((TABLES/(prefix+".json")).read_text())["members"]
    if members != ffd._tl_members:
        raise ValueError(f"Lane member ordering differs in {prefix}")
    masks, sizes = sample_masks(seed)
    fitted, exact = np.zeros(len(masks)), np.zeros(len(masks))
    with np.load(TABLES/(prefix+".npz")) as tables:
        for lane, agents in members.items():
            index = np.zeros_like(masks)
            for bit, agent in enumerate(agents):
                index |= ((masks >> agent) & 1) << bit
            fitted += ffd._tl_costs[lane][index]
            exact += tables[lane][index]
    valid = exact > 0
    gaps = np.zeros(len(masks))
    gaps[valid] = 100 * (fitted[valid] - exact[valid]) / exact[valid]
    for value, field in [(gaps[valid].mean(),"coalition_gap_pct_mean"),
                         (gaps[valid].max(),"coalition_gap_pct_max")]:
        if not np.isclose(value,record[field],rtol=1e-10,atol=1e-12):
            raise ValueError(f"Could not reproduce {prefix} {field}")
    keep = (sizes >= 5) & valid
    worst = np.flatnonzero(keep)[np.argmax(gaps[keep])]
    return int(valid.sum()), int(np.count_nonzero(keep & (gaps > 2))), (
        float(gaps[worst]),name,seed,int(sizes[worst]),float(fitted[worst]),float(exact[worst]))


if __name__ == "__main__":
    records = json.loads(ARCHIVE.read_text())["per_cell"]
    checks = [audit(r) for r in records if r["coalition_gap_pct_mean"] is not None]
    print("Coalition evaluations:",sum(row[0] for row in checks))
    print("Size >= 5 with gap above 2%:",sum(row[1] for row in checks))
    print("Largest gap (percent, structure, seed, size, FFD, exact):",max(row[2] for row in checks))
