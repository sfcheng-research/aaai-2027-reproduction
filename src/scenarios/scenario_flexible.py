"""
Flexible-n market-structure presets for the v3 scalability experiments.

``scenario_20ff.py`` and the original exp2 generators are hard-fixed at 20
forwarders. This module exposes the *same experiment semantics* at arbitrary
``n`` by (a) selecting a role mix (Large/Mid/Small **percentages**) and (b)
reproducing the paper's fixed tradelane topology:

  - the **15-lane** hub+niche network (5 busy hub lanes + 10 sparse niche lanes)
    for the realistic / Top-heavy / Fragmented structures, and
  - the **3-lane** hub-only network for the Homogeneous structure.

Only the *role percentages* change between structures; the tradelane counts are
absolute (15 / 15 / 3) and independent of ``n``, exactly as in the n=20 paper.
This restores the paper's qualitative ordering at any ``n`` (Homogeneous needs
the most subsidy because all agents pile onto 3 shared lanes; the niche
differentiation of the 15-lane structures lowers sub-coalition deviation
incentives).

Topology, shipment/box ranges, container-rate ranges and the feasibility repair
are lifted verbatim from the n=20 ``exp2_subsidies`` generators so the per-tradelane
cost game matches the paper; only the per-role *counts* and the lane-coverage
assignment are generalized from hand-listed n=20 tables to a deterministic,
percentage-driven rule that works at any ``n``.

Each ``gen_*`` returns ``(forwarders, roles)`` where ``roles`` maps agent index
-> role string. Roles are assigned in contiguous blocks (Large, then Mid, then
Small), matching the n=20 layout and keeping the exp3 arrival-order grouping
trivial.
"""

import random
from collections import defaultdict
from typing import Dict, List, Tuple

from src.core.ffcp_solver import Forwarder

# -- Fixed tradelane topology (verbatim from exp2_subsidies) ------------------
HUB_TLS = ["SHA-RTM", "SIN-LAX", "HKG-FRA", "PVG-DXB", "TPE-HAM"]          # 5 hubs
NICHE_TLS = ["SGN-SOU", "BKK-DAR", "NGB-GUA", "MNL-SYD", "CMB-MRS",
             "HAN-GDN", "SUB-JED", "DAC-PIR", "CEB-AKL", "RGN-GOT"]        # 10 niche
HOMOGENEOUS_HUBS = HUB_TLS[:3]   # Homogeneous packs everyone onto 3 hub lanes

# Per-role container-cost ranges (cheaper boxes for the large players -> the
# source of collaboration savings) and per-tradelane shipment / box counts.
RATE_RANGES = {"Large": (500, 650), "Mid": (850, 1050), "Small": (1000, 1250)}
VOL_CONFIG = {
    "Large": {"hub": (40, 80), "niche": (15, 30)},
    "Mid":   {"hub": (15, 30), "niche": (8, 15)},
    "Small": {"hub": (8, 15),  "niche": (5, 10)},
}
BOX_CONFIG = {
    "Large": {"hub": (15, 30), "niche": (8, 15)},
    "Mid":   {"hub": (8, 15),  "niche": (4, 8)},
    "Small": {"hub": (4, 8),   "niche": (3, 6)},
}

# Role mixes (percentages) approximating the n=20 reference structures.
ROLE_MIX = {
    "realistic":   {"Large": 0.15, "Mid": 0.35, "Small": 0.50},  # ~ 3L/7M/10S
    "top_heavy":   {"Large": 0.25, "Mid": 0.25, "Small": 0.50},  # ~ 5L/5M/10S
    "fragmented":  {"Large": 0.05, "Mid": 0.15, "Small": 0.80},  # ~ 1L/3M/16S
    "homogeneous": {"Large": 0.15, "Mid": 0.35, "Small": 0.50},  # ~ 3L/7M/10S
}


# -- Role assignment (contiguous blocks, percentage-driven) -------------------

def _role_counts(n: int, rf: Dict[str, float]) -> Tuple[int, int, int]:
    n_large = max(1, round(rf["Large"] * n))
    n_mid = max(1, round(rf["Mid"] * n))
    n_small = max(0, n - n_large - n_mid)
    return n_large, n_mid, n_small


def _assign_roles_blocks(n: int, rf: Dict[str, float]) -> List[str]:
    n_large, n_mid, n_small = _role_counts(n, rf)
    roles = ["Large"] * n_large + ["Mid"] * n_mid + ["Small"] * n_small
    return roles[:n] + ["Small"] * (n - len(roles))  # guard tiny-n rounding


# -- Lane coverage: deterministic generalization of the n=20 hand tables ------

def _coverage_15lane(roles: List[str]) -> List[List[str]]:
    """Assign each forwarder to lanes on the 15-lane (5 hub + 10 niche) network.

    Large : 4 of 5 hubs (rotating) + 2 niches (rotating)  -> broad coverage.
    Mid   : 2-3 hubs (rotating), no niche.
    Small : 1 hub + 1 niche (both rotating)               -> niche specialization.

    Rotations spread membership so hubs stay busy (high L) while each niche is
    served by only a couple of forwarders, mirroring the n=20 layout.
    """
    cover: List[List[str]] = []
    li = mi = si = 0
    for role in roles:
        if role == "Large":
            hubs = [HUB_TLS[(li + k) % 5] for k in range(4)]
            niches = [NICHE_TLS[(2 * li) % 10], NICHE_TLS[(2 * li + 1) % 10]]
            cover.append(hubs + niches)
            li += 1
        elif role == "Mid":
            k = 2 + (mi % 2)  # alternate 2 / 3 hubs
            cover.append([HUB_TLS[(mi + j) % 5] for j in range(k)])
            mi += 1
        else:  # Small
            cover.append([HUB_TLS[si % 5], NICHE_TLS[si % 10]])
            si += 1
    return cover


def _coverage_3hub(roles: List[str]) -> List[List[str]]:
    """Homogeneous network: everyone piles onto the 3 hub lanes (max overlap).

    Large : all 3 hubs.  Mid : 2-3 hubs (rotating).  Small : 1-2 hubs (rotating).
    """
    h = HOMOGENEOUS_HUBS
    cover: List[List[str]] = []
    li = mi = si = 0
    for role in roles:
        if role == "Large":
            cover.append(list(h))
            li += 1
        elif role == "Mid":
            if mi % 4 == 3:
                cover.append(list(h))                      # occasionally all 3
            else:
                cover.append([h[mi % 3], h[(mi + 1) % 3]])  # 2 hubs
            mi += 1
        else:  # Small
            if si % 2 == 0:
                cover.append([h[si % 3], h[(si + 1) % 3]])  # 2 hubs
            else:
                cover.append([h[si % 3]])                   # 1 hub
            si += 1
    return cover


# -- Forwarder construction + feasibility repair (from exp2_subsidies) --------

def _make_forwarder(name: str, role: str, tls: List[str],
                    rng: random.Random) -> Forwarder:
    fwd = Forwarder(name=name)
    rate_range = RATE_RANGES[role]
    for tl in tls:
        tl_type = "hub" if tl in HUB_TLS else "niche"
        n_ship = rng.randint(*VOL_CONFIG[role][tl_type])
        volumes = [rng.randint(1, 29) for _ in range(n_ship)]
        fwd.add_shipments(tl, volumes)
        cost = rng.randint(*rate_range)
        n_boxes = rng.randint(*BOX_CONFIG[role][tl_type])
        fwd.add_service(tl, cost, n_boxes)
    return fwd


def _ensure_feasibility(forwarders: List[Forwarder], rng: random.Random) -> None:
    """Ensure each forwarder and each tradelane has enough boxes (verbatim from
    exp2_subsidies): guarantees v(C) is well-defined for every coalition."""
    for fwd in forwarders:
        for tl, vols in fwd.shipments.items():
            if not vols:
                continue
            available = sum(s.num_boxes for s in fwd.services.get(tl, []))
            if available < len(vols):
                rates = [s.cost for svcs in fwd.services.values() for s in svcs]
                fwd.add_service(tl, max(rates) if rates else 1100,
                                len(vols) - available)

    tl_ship_count: Dict[str, int] = defaultdict(int)
    tl_box_count: Dict[str, int] = defaultdict(int)
    for fwd in forwarders:
        for tl, vols in fwd.shipments.items():
            tl_ship_count[tl] += len(vols)
        for tl, svcs in fwd.services.items():
            for svc in svcs:
                tl_box_count[tl] += svc.num_boxes
    for tl, needed in tl_ship_count.items():
        if tl_box_count[tl] < needed:
            deficit = needed - tl_box_count[tl]
            for fwd in forwarders:
                if tl in fwd.services:
                    fwd.add_service(tl, rng.randint(900, 1100), deficit)
                    break


def _build(name: str, n: int, seed: int, coverage_fn) -> Tuple[List[Forwarder],
                                                               Dict[int, str]]:
    rf = ROLE_MIX[name]
    rng = random.Random(seed)
    roles_list = _assign_roles_blocks(n, rf)
    coverage = coverage_fn(roles_list)
    forwarders = [_make_forwarder(f"F{i + 1}", roles_list[i], coverage[i], rng)
                  for i in range(n)]
    _ensure_feasibility(forwarders, rng)
    roles = {i: roles_list[i] for i in range(n)}
    return forwarders, roles


# -- Public presets -----------------------------------------------------------

def gen_realistic(n: int = 20, seed: int = 42
                  ) -> Tuple[List[Forwarder], Dict[int, str]]:
    """exp3 base structure: 15/35/50 mix on the 15-lane hub+niche network."""
    return _build("realistic", n, seed, _coverage_15lane)


def gen_top_heavy(n: int = 20, seed: int = 42
                  ) -> Tuple[List[Forwarder], Dict[int, str]]:
    """exp2 "Concentrated/Top-heavy": 25/25/50, 15-lane network."""
    return _build("top_heavy", n, seed, _coverage_15lane)


def gen_fragmented(n: int = 20, seed: int = 42
                   ) -> Tuple[List[Forwarder], Dict[int, str]]:
    """exp2 "Fragmented": 5/15/80, 15-lane network."""
    return _build("fragmented", n, seed, _coverage_15lane)


def gen_homogeneous(n: int = 20, seed: int = 42
                    ) -> Tuple[List[Forwarder], Dict[int, str]]:
    """exp2 "Homogeneous": 15/35/50 on 3 shared hub lanes (max overlap, dense).

    Per-lane size L ~ n grows with n, so the decomposed Shapley uses its
    Monte-Carlo fallback once a hub exceeds the exact-cost threshold.
    """
    return _build("homogeneous", n, seed, _coverage_3hub)


# name -> (label, gen_func, is_dense) -- analogue of exp2_subsidies.SCENARIOS.
STRUCTURES = {
    "A_top_heavy":   ("Concentrated (25/25/50)", gen_top_heavy,   False),
    "B_fragmented":  ("Fragmented (5/15/80)",    gen_fragmented,  False),
    "C_homogeneous": ("Homogeneous (15/35/50)",  gen_homogeneous, True),
}


def roles_of(forwarders: List[Forwarder], n: int, seed: int,
             structure: str) -> Dict[int, str]:
    """Recover the role map for a preset by name (block assignment is
    deterministic and seed-independent)."""
    roles_list = _assign_roles_blocks(len(forwarders), ROLE_MIX[structure])
    return {i: roles_list[i] for i in range(len(forwarders))}


if __name__ == "__main__":
    from src.scenarios.scenario_scalable import scenario_stats

    presets = [
        ("realistic",   gen_realistic),
        ("top_heavy",   gen_top_heavy),
        ("fragmented",  gen_fragmented),
        ("homogeneous", gen_homogeneous),
    ]
    for n in (20, 30):
        print(f"\nn = {n}")
        print(f"  {'preset':>12} | {'lanes':>5} | {'L':>3} | {'avgL':>5} | "
              f"{'precompute_subsets':>18} | role counts")
        for name, fn in presets:
            forwarders, roles = fn(n=n)
            s = scenario_stats(forwarders)
            rc = {r: sum(1 for v in roles.values() if v == r)
                  for r in ("Large", "Mid", "Small")}
            print(f"  {name:>12} | {s['n_lanes']:>5} | {s['max_lane']:>3} | "
                  f"{s['avg_lane']:>5.1f} | {s['precompute_subsets']:>18,} | {rc}")
