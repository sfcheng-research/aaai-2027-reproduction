"""
Realistic 20-forwarder scenario -- extension of 15ff structure.

Structure:
  - 3 Large dominant players (4-5 hub + 2-3 niche each)
  - 7 Mid regional players (2-3 hub each)
  - 10 Small niche specialists (1 niche + 1 hub each)

Tradelanes (15 total):
  Hub (5):    SHA-RTM, SIN-LAX, HKG-FRA, PVG-DXB, TPE-HAM
  Niche (10): SGN-SOU, BKK-DAR, NGB-GUA, MNL-SYD, CMB-MRS,
              HAN-GDN, SUB-JED, DAC-PIR, CEB-AKL, RGN-GOT

Design ensures:
  - Each niche route has exactly 2 forwarders (1 large + 1 small specialist)
  - All forwarders overlap on at least 1 hub route
  - Large forwarders don't overlap on niche routes
  - Mid forwarders collectively cover all hub routes
"""

import random
from collections import defaultdict
from typing import List

# Import from src.core
from src.core.ffcp_solver import Forwarder


HUB_TLS = {"SHA-RTM", "SIN-LAX", "HKG-FRA", "PVG-DXB", "TPE-HAM"}
NICHE_TLS = {"SGN-SOU", "BKK-DAR", "NGB-GUA", "MNL-SYD", "CMB-MRS",
             "HAN-GDN", "SUB-JED", "DAC-PIR", "CEB-AKL", "RGN-GOT"}

CONFIGS = [
    # Large: 4-5 hub + 2-3 niche each, non-overlapping niche assignments
    # F1: niches SGN-SOU, BKK-DAR, CMB-MRS
    ("F1",  "Large", ["SHA-RTM", "SIN-LAX", "HKG-FRA", "PVG-DXB",
                       "SGN-SOU", "BKK-DAR", "CMB-MRS"]),
    # F2: niches NGB-GUA, MNL-SYD, HAN-GDN, SUB-JED
    ("F2",  "Large", ["SHA-RTM", "SIN-LAX", "HKG-FRA", "TPE-HAM",
                       "NGB-GUA", "MNL-SYD", "HAN-GDN", "SUB-JED"]),
    # F3: niches DAC-PIR, CEB-AKL, RGN-GOT
    ("F3",  "Large", ["SHA-RTM", "PVG-DXB", "HKG-FRA", "TPE-HAM",
                       "DAC-PIR", "CEB-AKL", "RGN-GOT"]),

    # Mid: 2-3 hub routes each
    ("F4",  "Mid",   ["SHA-RTM", "SIN-LAX", "HKG-FRA"]),
    ("F5",  "Mid",   ["SIN-LAX", "HKG-FRA", "PVG-DXB"]),
    ("F6",  "Mid",   ["SHA-RTM", "PVG-DXB", "TPE-HAM"]),
    ("F7",  "Mid",   ["SHA-RTM", "SIN-LAX", "PVG-DXB"]),
    ("F8",  "Mid",   ["HKG-FRA", "TPE-HAM"]),
    ("F9",  "Mid",   ["SIN-LAX", "PVG-DXB", "TPE-HAM"]),
    ("F10", "Mid",   ["SHA-RTM", "HKG-FRA", "TPE-HAM"]),

    # Small: 1 niche + 1 hub each (each niche paired with exactly 1 large)
    ("F11", "Small", ["BKK-DAR", "HKG-FRA"]),       # niche shared with F1
    ("F12", "Small", ["MNL-SYD", "PVG-DXB"]),       # niche shared with F2
    ("F13", "Small", ["SGN-SOU", "SHA-RTM"]),        # niche shared with F1
    ("F14", "Small", ["NGB-GUA", "SIN-LAX"]),        # niche shared with F2
    ("F15", "Small", ["CMB-MRS", "TPE-HAM"]),        # niche shared with F1
    ("F16", "Small", ["HAN-GDN", "HKG-FRA"]),       # niche shared with F2
    ("F17", "Small", ["SUB-JED", "SHA-RTM"]),        # niche shared with F2
    ("F18", "Small", ["DAC-PIR", "SIN-LAX"]),        # niche shared with F3
    ("F19", "Small", ["CEB-AKL", "PVG-DXB"]),       # niche shared with F3
    ("F20", "Small", ["RGN-GOT", "TPE-HAM"]),       # niche shared with F3
]

RATE_RANGES = {
    "Large": (500, 650),
    "Mid":   (850, 1050),
    "Small": (1000, 1250),
}

VOL_CONFIG = {
    "Large":  {"hub": (40, 80), "niche": (15, 30)},
    "Mid":    {"hub": (15, 30), "niche": (8, 15)},
    "Small":  {"hub": (8, 15),  "niche": (5, 10)},
}

BOX_CONFIG = {
    "Large":  {"hub": (15, 30), "niche": (8, 15)},
    "Mid":    {"hub": (8, 15),  "niche": (4, 8)},
    "Small":  {"hub": (4, 8),   "niche": (3, 6)},
}

ROLES = {i: cfg[1] for i, cfg in enumerate(CONFIGS)}


def generate_20ff_scenario(seed: int = 42) -> List[Forwarder]:
    rng = random.Random(seed)

    forwarders = []
    for name, role, tls in CONFIGS:
        fwd = Forwarder(name=name)
        rate_range = RATE_RANGES[role]
        for tl in tls:
            tl_type = "hub" if tl in HUB_TLS else "niche"
            ship_range = VOL_CONFIG[role][tl_type]
            box_range = BOX_CONFIG[role][tl_type]

            n_shipments = rng.randint(*ship_range)
            volumes = [rng.randint(1, 29) for _ in range(n_shipments)]
            fwd.add_shipments(tl, volumes)

            cost = rng.randint(*rate_range)
            n_boxes = rng.randint(*box_range)
            fwd.add_service(tl, cost, n_boxes)
        forwarders.append(fwd)

    _ensure_feasibility(forwarders, rng)
    return forwarders


def _ensure_feasibility(forwarders: List[Forwarder], rng) -> None:
    for fwd in forwarders:
        for tl, vols in fwd.shipments.items():
            if not vols:
                continue
            needed = len(vols)
            available = sum(s.num_boxes for s in fwd.services.get(tl, []))
            if available < needed:
                existing_rates = [s.cost for svcs in fwd.services.values() for s in svcs]
                fallback_rate = max(existing_rates) if existing_rates else 1100
                fwd.add_service(tl, fallback_rate, needed - available)

    tl_shipments = defaultdict(list)
    tl_boxes = defaultdict(int)
    for fwd in forwarders:
        for tl, vols in fwd.shipments.items():
            tl_shipments[tl].extend(vols)
        for tl, svcs in fwd.services.items():
            for svc in svcs:
                tl_boxes[tl] += svc.num_boxes

    for tl, shipments in tl_shipments.items():
        needed = len(shipments)
        if tl_boxes[tl] < needed:
            deficit = needed - tl_boxes[tl]
            for fwd in forwarders:
                if tl in fwd.services:
                    fwd.add_service(tl, rng.randint(900, 1100), deficit)
                    break


def print_scenario(forwarders: List[Forwarder]) -> None:
    print(f"{'Name':>5} | {'Role':>6} | {'TLs':>3} | {'Shipments':>9} | "
          f"{'Boxes':>5} | Tradelanes")
    print("-" * 95)
    for i, fwd in enumerate(forwarders):
        tls = list(fwd.shipments.keys())
        n_ship = sum(len(v) for v in fwd.shipments.values())
        n_box = sum(s.num_boxes for svcs in fwd.services.values() for s in svcs)
        tl_str = ", ".join(tls)
        print(f"{fwd.name:>5} | {ROLES[i]:>6} | {len(tls):>3} | "
              f"{n_ship:>9} | {n_box:>5} | {tl_str}")


if __name__ == "__main__":
    forwarders = generate_20ff_scenario()
    print_scenario(forwarders)
