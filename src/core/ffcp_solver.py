"""
Freight Forwarder Collaboration Problem (FFCP) solver.

Each forwarder has:
- A set of tradelanes (port pairs) they operate on
- Container services on each tradelane: (cost_per_box, num_boxes)
- Shipments on each tradelane: list of volumes in [1, 29] cbm

When a coalition collaborates, for each tradelane:
1. Pool all shipments from coalition members on that tradelane
2. Pool all container services (boxes) from coalition members on that tradelane
3. Use arc-flow bin packing to find minimum containers needed (n*)
4. Pick the cheapest n* containers (sort by cost ascending)
5. Total cost for that tradelane = sum of costs of the n* cheapest containers

v(coalition) = sum of costs across all tradelanes.

Uses PuLP + CPLEX_CMD arc-flow formulation for optimal bin packing.
"""

import pulp
import os
import math
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional, FrozenSet
from dataclasses import dataclass, field
import itertools


CAPACITY = 30  # cbm per container


@dataclass
class ContainerService:
    """A container service on a tradelane."""
    tradelane: str
    cost: float        # cost per container
    num_boxes: int     # number of containers available


@dataclass
class Forwarder:
    """A freight forwarder."""
    name: str
    # tradelane -> list of shipment volumes
    shipments: Dict[str, List[int]] = field(default_factory=dict)
    # tradelane -> list of ContainerService
    services: Dict[str, List[ContainerService]] = field(default_factory=dict)

    def add_service(self, tradelane: str, cost: float, num_boxes: int):
        if tradelane not in self.services:
            self.services[tradelane] = []
        self.services[tradelane].append(
            ContainerService(tradelane, cost, num_boxes)
        )

    def add_shipments(self, tradelane: str, volumes: List[int]):
        if tradelane not in self.shipments:
            self.shipments[tradelane] = []
        self.shipments[tradelane].extend(volumes)


def _get_threads() -> int:
    return os.cpu_count() or 1


_ARCFLOW_SOLVERS: Dict[Tuple[int, int], object] = {}


def _arcflow_solver(threads: int, time_limit: float):
    """PuLP solver for the arc-flow model, cached per (threads, time limit).

    Prefers the CPLEX command line (the original behaviour), falls back to the
    CPLEX Python API where only the pip wheel is installed (same portability
    problem ``cplex_env.py`` solves for the LP/QP side), then to CBC."""
    key = (threads, int(time_limit))
    if key not in _ARCFLOW_SOLVERS:
        cmd = pulp.CPLEX_CMD(msg=0, timeLimit=int(time_limit),
                             options=[f"set threads {threads}"])
        if cmd.available():
            solver = cmd
        else:
            py = pulp.CPLEX_PY(msg=0, timeLimit=int(time_limit),
                               threads=threads)
            solver = py if py.available() else pulp.PULP_CBC_CMD(
                msg=0, timeLimit=int(time_limit), threads=threads)
        _ARCFLOW_SOLVERS[key] = solver
    return _ARCFLOW_SOLVERS[key]


def solve_binpacking_arcflow(sizes: List[int], capacity: int = CAPACITY,
                             threads: Optional[int] = None,
                             time_limit: float = 60.0, *, require_optimal: bool = False) -> int:
    """
    Solve bin packing via arc-flow. Returns minimum number of bins needed.
    Uses PuLP + CPLEX (command line where available, else the Python API).
    """
    if not sizes:
        return 0

    if threads is None:
        threads = _get_threads()

    C = capacity
    counts = Counter(sizes)
    unique_sizes = sorted(counts.keys())

    # FFD upper bound
    ub = _ffd_count(sizes, capacity)

    # Build model
    prob = pulp.LpProblem("ArcFlowBinPacking", pulp.LpMinimize)

    # Item arcs: x[d, w] = flow on arc (d, d+w) for item of size w
    x = {}
    for w in unique_sizes:
        for d in range(C - w + 1):
            x[d, w] = pulp.LpVariable(f"x_{d}_{d+w}_{w}", lowBound=0,
                                       upBound=ub * counts[w], cat="Integer")

    # Loss arcs: l[d] = flow on arc (d, C) for waste
    l = {}
    for d in range(1, C):
        l[d] = pulp.LpVariable(f"l_{d}", lowBound=0, upBound=ub, cat="Integer")

    # Bin count variable
    B = pulp.LpVariable("B", lowBound=0, upBound=ub, cat="Integer")

    # Objective
    prob += B, "MinBins"

    # Flow conservation at each node
    for node in range(C + 1):
        inflow = []
        outflow = []

        if node == 0:
            inflow.append(B)
        if node == C:
            outflow.append(B)

        # Item arcs entering this node: arc (node - w, node)
        for w in unique_sizes:
            src = node - w
            if 0 <= src <= C - w:
                if (src, w) in x:
                    inflow.append(x[src, w])

        # Item arcs leaving this node: arc (node, node + w)
        for w in unique_sizes:
            dst = node + w
            if dst <= C and (node, w) in x:
                outflow.append(x[node, w])

        # Loss arcs entering sink
        if node == C and l:
            for d in l:
                inflow.append(l[d])

        # Loss arc leaving node
        if 1 <= node < C:
            outflow.append(l[node])

        if inflow or outflow:
            prob += (pulp.lpSum(inflow) == pulp.lpSum(outflow),
                     f"flow_node_{node}")

    # Demand constraints
    for w in unique_sizes:
        arcs_w = [x[d, w] for d in range(C - w + 1) if (d, w) in x]
        prob += (pulp.lpSum(arcs_w) >= counts[w], f"demand_{w}")

    # Solve
    prob.solve(_arcflow_solver(threads, time_limit))

    if require_optimal and (prob.status != pulp.LpStatusOptimal
                            or prob.sol_status != pulp.LpSolutionOptimal):
        raise RuntimeError(f"Exact packing was not certified: status={prob.status}, solution={prob.sol_status}")
    if prob.status == pulp.constants.LpStatusOptimal:
        return int(round(pulp.value(B)))
    return ub


def _ffd_count(sizes: List[int], capacity: int = CAPACITY) -> int:
    """First Fit Decreasing bin count."""
    if not sizes:
        return 0
    sorted_sizes = sorted(sizes, reverse=True)
    bin_remaining = []
    for s in sorted_sizes:
        placed = False
        for j in range(len(bin_remaining)):
            if bin_remaining[j] >= s:
                bin_remaining[j] -= s
                placed = True
                break
        if not placed:
            bin_remaining.append(capacity - s)
    return len(bin_remaining)


def solve_ffcp(forwarders: List[Forwarder],
               coalition: Optional[List[int]] = None,
               threads: Optional[int] = None) -> float:
    """
    Solve FFCP for a coalition of forwarders.

    For each tradelane in the coalition:
    1. Pool all shipments
    2. Find minimum containers needed via arc-flow
    3. Pick cheapest containers available

    Args:
        forwarders: list of all Forwarder objects
        coalition: indices of forwarders in the coalition (default: all)
        threads: solver threads

    Returns:
        Minimum total shipping cost v(coalition)
    """
    if coalition is None:
        coalition = list(range(len(forwarders)))

    if threads is None:
        threads = _get_threads()

    coalition_fwds = [forwarders[i] for i in coalition]

    # Gather shipments and services per tradelane
    tradelane_shipments: Dict[str, List[int]] = defaultdict(list)
    # (cost, count) pairs per tradelane
    tradelane_boxes: Dict[str, List[Tuple[float, int]]] = defaultdict(list)

    for fwd in coalition_fwds:
        for tl, vols in fwd.shipments.items():
            tradelane_shipments[tl].extend(vols)
        for tl, svcs in fwd.services.items():
            for svc in svcs:
                tradelane_boxes[tl].append((svc.cost, svc.num_boxes))

    total_cost = 0.0

    for tl, shipments in tradelane_shipments.items():
        if not shipments:
            continue

        # Minimum containers needed
        n_needed = solve_binpacking_arcflow(shipments, CAPACITY, threads)

        # Available boxes on this tradelane, sorted by cost
        boxes = tradelane_boxes.get(tl, [])
        # Expand (cost, count) into individual box costs, sorted ascending
        all_box_costs = []
        for cost, count in boxes:
            all_box_costs.extend([cost] * count)
        all_box_costs.sort()

        if len(all_box_costs) < n_needed:
            raise ValueError(
                f"Infeasible: tradelane {tl} needs {n_needed} containers "
                f"but only {len(all_box_costs)} available"
            )

        # Pick cheapest n_needed containers
        total_cost += sum(all_box_costs[:n_needed])

    return total_cost


def solve_ffcp_ffd(forwarders: List[Forwarder],
                   coalition: Optional[List[int]] = None) -> float:
    """
    Solve FFCP using FFD heuristic for bin packing (no MIP solver needed).

    Same logic as solve_ffcp but replaces arc-flow MIP with First Fit Decreasing.
    Measured against exact arc-flow packing over 317,600 lane subsets of the
    three n=30 market structures (``src/experiments/exp11_ffd_audit.py``): FFD
    matches the optimal bin count on 92.8% of them and is never more than two
    bins over. The earlier "~99%, ~0.6%" note in this docstring was undocumented
    and is superseded; see results/exp11_ffd_audit/results.json for the gaps in
    cost, Shapley value, and subadditivity.
    """
    if coalition is None:
        coalition = list(range(len(forwarders)))

    coalition_fwds = [forwarders[i] for i in coalition]

    tradelane_shipments: Dict[str, List[int]] = defaultdict(list)
    tradelane_boxes: Dict[str, List[Tuple[float, int]]] = defaultdict(list)

    for fwd in coalition_fwds:
        for tl, vols in fwd.shipments.items():
            tradelane_shipments[tl].extend(vols)
        for tl, svcs in fwd.services.items():
            for svc in svcs:
                tradelane_boxes[tl].append((svc.cost, svc.num_boxes))

    total_cost = 0.0

    for tl, shipments in tradelane_shipments.items():
        if not shipments:
            continue

        n_needed = _ffd_count(shipments, CAPACITY)

        boxes = tradelane_boxes.get(tl, [])
        all_box_costs = []
        for cost, count in boxes:
            all_box_costs.extend([cost] * count)
        all_box_costs.sort()

        if len(all_box_costs) < n_needed:
            raise ValueError(
                f"Infeasible: tradelane {tl} needs {n_needed} containers "
                f"but only {len(all_box_costs)} available"
            )

        total_cost += sum(all_box_costs[:n_needed])

    return total_cost


def compute_all_coalition_costs(
    forwarders: List[Forwarder],
    threads: Optional[int] = None,
) -> Dict[FrozenSet[int], float]:
    """
    Compute v(C) for all coalitions C subseteq N.

    Returns dict mapping frozenset of forwarder indices -> cost.
    """
    if threads is None:
        threads = _get_threads()

    n = len(forwarders)
    costs = {}

    # Empty coalition
    costs[frozenset()] = 0.0

    for size in range(1, n + 1):
        for combo in itertools.combinations(range(n), size):
            coalition = list(combo)
            cost = solve_ffcp(forwarders, coalition, threads)
            costs[frozenset(combo)] = cost

    return costs


def compute_shapley_values(
    forwarders: List[Forwarder],
    coalition_costs: Optional[Dict[FrozenSet[int], float]] = None,
    threads: Optional[int] = None,
) -> List[float]:
    """
    Compute Shapley values for all forwarders.
    """
    n = len(forwarders)

    if coalition_costs is None:
        coalition_costs = compute_all_coalition_costs(forwarders, threads)

    shapley = [0.0] * n

    for i in range(n):
        others = [j for j in range(n) if j != i]
        for size in range(n):
            for combo in itertools.combinations(others, size):
                S = frozenset(combo)
                S_with_i = S | {i}
                weight = (math.factorial(size) * math.factorial(n - size - 1)
                          / math.factorial(n))
                marginal = coalition_costs[S_with_i] - coalition_costs[S]
                shapley[i] += weight * marginal

    return shapley
