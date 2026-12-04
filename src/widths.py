"""Rebuild Table B.1 from lane membership, without allocating any cost tables."""

import csv
import re
from collections import defaultdict
from pathlib import Path

from src.core.separation_dp import min_fill_order
from src.paths import RESULTS, OUTPUT
from src.scenarios.scenario_flexible import STRUCTURES
from src.scenarios.scenario_scalable import generate_scenario


def width(forwarders):
    members = defaultdict(list)
    for i, forwarder in enumerate(forwarders):
        for lane in set(forwarder.shipments) | set(forwarder.services):
            members[lane].append(i)
    scopes = [(lane, tuple(members[lane])) for lane in sorted(members)]
    _, induced_width = min_fill_order(list(range(len(forwarders))), scopes)
    return max(len(group) for _, group in scopes), induced_width


def compute(destination=OUTPUT / "tables"):
    records = []
    for name in ("A_top_heavy", "B_fragmented", "C_homogeneous"):
        for n in (30, 40):
            forwarders, _ = STRUCTURES[name][1](n=n, seed=42)
            records.append((name, n, *width(forwarders)))
    for mode, cap, sizes in (
        ("sparse", 10, (40, 160, 320, 1280)),
        ("sparse", 28, (100, 300)),
        ("dense", 10, (40, 60)),
    ):
        for n in sizes:
            fw = generate_scenario(n, seed=42, mode=mode, max_lane=cap)
            records.append(
                (f"{mode}-{cap}" if mode == "sparse" else mode, n, *width(fw))
            )
    published = []
    for line in (RESULTS / "paper_tables/widths.tex").read_text().splitlines():
        cells = line.split("&")
        if len(cells) == 4 and cells[-1].strip().endswith(r"\\"):
            try:
                published.append(
                    tuple(int(re.sub(r"[^0-9]", "", x)) for x in cells[1:])
                )
            except ValueError:
                continue
    if [r[1:] for r in records] != published:
        raise ValueError("The generated market geometry differs from Table B.1")
    Path(destination).mkdir(parents=True, exist_ok=True)
    with (Path(destination) / "widths.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("family", "n", "max_lane", "min_fill_width"))
        writer.writerows(records)
    print(f"All {len(records)} geometries reproduce Table B.1.")


if __name__ == "__main__":
    compute()
