"""
Parameterized scenario generator for the scalability study.

``scenario_20ff.py`` is fixed at 20 forwarders; this module produces scenarios
for arbitrary ``n`` in two families that probe opposite ends of the per-lane
decomposition:

  - ``mode="sparse"``: a realistic freight network where each forwarder operates
    on a few lanes and **per-lane membership is capped at ``max_lane``**. As n
    grows the number of lanes grows but the maximum per-lane coalition size L
    stays bounded -- so exact per-lane Shapley (cost sum_l 2^|F_l|) and lazy
    separation stay tractable. This is the headline "scales with L, not n" case.

  - ``mode="dense"``: a few fixed hub lanes onto which all forwarders pile, so L
    grows roughly linearly with n. Exact per-lane work then blows up as 2^L --
    the stress family that exposes the wall and is where the Monte-Carlo
    fallback (``shapley_decomposed``) becomes necessary.

Feasibility is guaranteed by construction: each forwarder books one container
service per shipment on each lane it serves, so for every coalition the pooled
container count >= the FFD bin count of the pooled shipments (FFD never uses more
bins than items). Container *costs* vary by role, so pooling still yields
collaboration savings. Output is a ``List[Forwarder]`` compatible with
``LazyCoalitionCache``.
"""

import random
from collections import defaultdict
from typing import Dict, List

from src.core.ffcp_solver import Forwarder, CAPACITY

# Role mix (~ the 3L / 7M / 10S proportions of the 20ff scenario).
ROLE_FRACTIONS = {"Large": 0.15, "Mid": 0.35, "Small": 0.50}

# Per-role container cost ranges (cheaper boxes for the large players -> the
# source of collaboration savings) and shipments-per-lane ranges.
RATE_RANGES = {"Large": (500, 650), "Mid": (850, 1050), "Small": (1000, 1250)}
SHIP_COUNT = {"Large": (30, 60), "Mid": (12, 24), "Small": (5, 12)}


def _assign_roles(n: int, rng: random.Random,
                  role_fractions: Dict[str, float] = None) -> List[str]:
    rf = role_fractions if role_fractions is not None else ROLE_FRACTIONS
    n_large = max(1, round(rf["Large"] * n))
    n_mid = max(1, round(rf["Mid"] * n))
    n_small = max(0, n - n_large - n_mid)
    pool = ["Large"] * n_large + ["Mid"] * n_mid + ["Small"] * n_small
    pool = pool[:n] + ["Small"] * (n - len(pool))  # guard tiny-n rounding
    rng.shuffle(pool)  # interleave so each lane gets a role mix
    return pool


def _sparse_lanes(n: int, max_lane: int) -> Dict[str, List[int]]:
    """Sliding-window lanes: each lane holds up to ``max_lane`` consecutive
    forwarders, windows overlap by half so members share lanes (overlap drives
    collaboration value), and L = max lane size stays <= ``max_lane``."""
    stride = max(1, max_lane // 2)
    lanes: Dict[str, List[int]] = {}
    lid = 0
    start = 0
    while start < n:
        members = list(range(start, min(start + max_lane, n)))
        lanes[f"L{lid}"] = members
        lid += 1
        if start + max_lane >= n:
            break
        start += stride
    return lanes


def _dense_lanes(n: int, n_hub: int, lanes_per_fwd: int) -> Dict[str, List[int]]:
    """A few hub lanes; every forwarder joins ``lanes_per_fwd`` of them
    (round-robin). Lane size ~ n * lanes_per_fwd / n_hub grows with n."""
    n_hub = max(1, min(n_hub, n))
    lanes_per_fwd = max(1, min(lanes_per_fwd, n_hub))
    lanes: Dict[str, List[int]] = {f"H{j}": [] for j in range(n_hub)}
    for i in range(n):
        for k in range(lanes_per_fwd):
            lanes[f"H{(i + k) % n_hub}"].append(i)
    return {tl: m for tl, m in lanes.items() if m}


def _build(n: int, lane_members: Dict[str, List[int]], roles: List[str],
           rng: random.Random) -> List[Forwarder]:
    forwarders = [Forwarder(name=f"F{i + 1}") for i in range(n)]
    for tl, members in lane_members.items():
        for i in members:
            role = roles[i]
            count = rng.randint(*SHIP_COUNT[role])
            volumes = [rng.randint(1, CAPACITY - 1) for _ in range(count)]
            forwarders[i].add_shipments(tl, volumes)
            # One container per shipment -> feasible for every sub-coalition.
            cost = rng.randint(*RATE_RANGES[role])
            forwarders[i].add_service(tl, cost, len(volumes))
    return forwarders


def generate_scenario(n: int, seed: int = 42, mode: str = "sparse",
                      max_lane: int = 10, n_hub: int = 4,
                      lanes_per_fwd: int = 2,
                      role_fractions: Dict[str, float] = None) -> List[Forwarder]:
    """Generate an ``n``-forwarder scenario. See module docstring for modes.

    ``role_fractions`` (Large/Mid/Small -> fraction) overrides the default
    ``ROLE_FRACTIONS`` mix; used by ``scenario_flexible`` to express the exp2
    market structures (Top-heavy / Fragmented / Homogeneous) at arbitrary n.
    """
    rng = random.Random(seed)
    roles = _assign_roles(n, rng, role_fractions)
    if mode == "sparse":
        lane_members = _sparse_lanes(n, max_lane)
    elif mode == "dense":
        lane_members = _dense_lanes(n, n_hub, lanes_per_fwd)
    else:
        raise ValueError(f"unknown mode: {mode!r}")
    return _build(n, lane_members, roles, rng)


def scenario_stats(forwarders: List[Forwarder]) -> Dict[str, float]:
    """Report n, lane count and the per-lane size distribution (L = max)."""
    lane_members: Dict[str, set] = defaultdict(set)
    for i, fwd in enumerate(forwarders):
        for tl in fwd.shipments:
            lane_members[tl].add(i)
    sizes = [len(m) for m in lane_members.values()]
    return {
        "n": len(forwarders),
        "n_lanes": len(sizes),
        "max_lane": max(sizes) if sizes else 0,
        "avg_lane": round(sum(sizes) / len(sizes), 2) if sizes else 0,
        "precompute_subsets": sum(2 ** s for s in sizes),
    }


if __name__ == "__main__":
    print("sparse (max_lane=10):")
    for n in (20, 40, 80, 160, 320):
        s = scenario_stats(generate_scenario(n, mode="sparse", max_lane=10))
        print(f"  n={n:4d}  lanes={s['n_lanes']:3d}  L={s['max_lane']:3d}  "
              f"avg={s['avg_lane']:5.1f}  precompute_subsets={s['precompute_subsets']:,}")
    print("\ndense (n_hub=4, lanes_per_fwd=2):")
    for n in (20, 28, 36, 44, 60):
        s = scenario_stats(generate_scenario(n, mode="dense"))
        print(f"  n={n:4d}  lanes={s['n_lanes']:3d}  L={s['max_lane']:3d}  "
              f"avg={s['avg_lane']:5.1f}  precompute_subsets={s['precompute_subsets']:,}")
