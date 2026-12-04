"""Exact core-stability separation by lane-factor variable elimination.

The subsidy separation problem asks for the most-violated core constraint:

    max_{C subseteq N}  f(C),   f(C) = sum_{i in C} w_i - v(C),   w_i = phi_i - e_i,

and v(C) = sum_l v_l(C & F_l) decomposes per tradelane (``LazyCoalitionCache``).
Writing z_i in {0,1} for "i in C", f is a sum of factors over the binary z:

    f(z) = sum_i w_i z_i  -  sum_l v_l({i in F_l : z_i = 1}),

i.e. one unary factor per agent and one factor per lane whose scope is the
lane's membership F_l. Maximizing a sum of factors over binary variables is
MAP inference; **bucket (variable) elimination** solves it exactly in
O(2^tw * poly) where ``tw`` is the treewidth of the agent co-occurrence graph
(agents sharing a lane form a clique). For the freight topology tw equals the
busiest-hub occupancy, which is << n for sparse markets -- so this replaces the
Theta(2^n) coalition scan in ``subsidy_solver_v2`` with a 2^tw computation.

This module is a separation *oracle*: it returns the single most-violated
coalition (and the optimal value). That is all the cutting-plane loop needs for
correctness; batching multiple cuts per round is a separate efficiency lever.

See ``src/experiments/bench_separation_dp.py`` for oracle-parity and end-to-end
validation against exhaustive enumeration.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np


# -- Lane factor scopes -------------------------------------------------------

def lane_scopes(cache, agent_list: Sequence[int]) -> List[Tuple[str, Tuple[int, ...]]]:
    """``[(tl, scope)]`` -- each lane's active membership, smallest scopes last
    irrelevant. ``scope`` is a sorted tuple of agent ids present on ``tl``."""
    active = set(agent_list)
    out = []
    for tl in cache.lanes:
        scope = tuple(sorted(cache.lane_agents(tl) & active))
        if scope:
            out.append((tl, scope))
    return out


def build_lane_factors(agent_list: Sequence[int], cache):
    """The lane factors ``g_l = -v_l`` (independent of the weights w), plus the
    scopes. Building these materializes 2^|F_l| lane costs per lane (the 2^L hub
    table); they are constant across cutting-plane rounds within an arrival, so
    cache them and rebuild only the unary w-factors per round."""
    scopes = lane_scopes(cache, agent_list)
    factors = []
    for tl, scope in scopes:
        m = len(scope)
        # Fast path: the cache's bitmask-indexed lane table as a view (no
        # per-entry Python loop); None when entries are still uncomputed.
        table = (cache.lane_factor_table(tl, scope)
                 if hasattr(cache, "lane_factor_table") else None)
        if table is not None:
            factors.append(_Factor(scope, table))
            continue
        # Fill in C-order (axis k <-> scope[k]) so the reshape into an
        # ``(2,)*m`` ndarray lines axes up with the scope.
        flat = [0.0] * (1 << m)
        for ci in range(1 << m):
            S = [scope[k] for k in range(m) if (ci >> (m - 1 - k)) & 1]
            flat[ci] = -cache.lane_cost(tl, S)
        factors.append(_Factor(scope, np.array(flat).reshape((2,) * m)))
    return factors, scopes


# -- Min-fill elimination order over the agent co-occurrence graph -------------

def min_fill_order(agent_list: Sequence[int],
                   scopes: Sequence[Tuple[str, Tuple[int, ...]]]
                   ) -> Tuple[List[int], int]:
    """Heuristic elimination order (min-fill) and the induced width (treewidth
    upper bound). Lanes contribute a clique on their membership."""
    adj: Dict[int, set] = {a: set() for a in agent_list}
    for _tl, scope in scopes:
        for i in range(len(scope)):
            for j in range(i + 1, len(scope)):
                adj[scope[i]].add(scope[j])
                adj[scope[j]].add(scope[i])

    remaining = set(agent_list)
    order, width = [], 0
    G = {a: set(nb) for a, nb in adj.items()}
    while remaining:
        best, best_key = None, None
        for v in remaining:
            nb = G[v] & remaining
            nbl = list(nb)
            fill = 0
            for a in range(len(nbl)):
                Ga = G[nbl[a]]
                for b in range(a + 1, len(nbl)):
                    if nbl[b] not in Ga:
                        fill += 1
            key = (fill, len(nb))
            if best is None or key < best_key:
                best, best_key = v, key
        v = best
        nb = list(G[v] & remaining)
        width = max(width, len(nb))
        for a in range(len(nb)):  # connect the neighborhood (fill-in)
            for b in range(a + 1, len(nb)):
                G[nb[a]].add(nb[b])
                G[nb[b]].add(nb[a])
        remaining.discard(v)
        order.append(v)
    return order, width


# -- Factor algebra (numpy tables; axis k <-> scope[k]) -------------------------

class _Factor:
    """A function over ``scope`` (sorted agent ids), stored as an ``(2,)*|scope|``
    numpy array with axis ``k`` indexing the inclusion (0/1) of ``scope[k]``.
    Combine/eliminate run as vectorized array ops so the per-entry cost is C, not
    Python -- the difference between losing and winning on the dense (tw~21) hub."""
    __slots__ = ("scope", "table")

    def __init__(self, scope: Tuple[int, ...], table: np.ndarray):
        self.scope = scope
        self.table = table


def _combine(f: _Factor, g: _Factor) -> _Factor:
    """Sum-combine two factors over the union of their scopes (numpy broadcast).

    Both scopes are sorted subsets of the sorted union, so reshaping each table
    with size-1 axes inserted for the missing variables lines the axes up; the
    add then broadcasts to the full ``(2,)*|union|`` table."""
    uvars = tuple(sorted(set(f.scope) | set(g.scope)))
    fset, gset = set(f.scope), set(g.scope)
    fshape = tuple(2 if u in fset else 1 for u in uvars)
    gshape = tuple(2 if u in gset else 1 for u in uvars)
    return _Factor(uvars, f.table.reshape(fshape) + g.table.reshape(gshape))


def _maximize_out(f: _Factor, x: int):
    """Max-eliminate ``x`` from ``f``; return (reduced factor, argmax record).

    The record is ``(x, rest_scope, argmax)`` where ``argmax`` is an ``(2,)*|rest|``
    integer array giving the value of ``x`` (0/1) attaining the max for each
    rest-assignment (indexed in scope order)."""
    xi = f.scope.index(x)
    rest = f.scope[:xi] + f.scope[xi + 1:]
    # argmax is 0/1: int8 keeps a 2^27-entry record at 128 MB, not 1 GB.
    return (_Factor(rest, f.table.max(axis=xi)),
            (x, rest, f.table.argmax(axis=xi).astype(np.int8)))


# -- The separation oracle -----------------------------------------------------

def separate_violation_dp(agent_list: Sequence[int], w: Dict[int, float], cache,
                          order: Sequence[int] = None, lane_factors=None,
                          scopes=None) -> Tuple[float, Tuple[int, ...]]:
    """Return ``(max_violation, coalition)`` for f(C) = sum_C w_i - v(C).

    ``max_violation`` is the global maximum of f over all coalitions; the
    caller compares it against a tolerance. ``coalition`` is an attaining set
    (empty or full => no proper violated coalition; both give f <= 0 here, so a
    positive value always corresponds to a proper coalition). ``order`` and
    ``lane_factors`` (from :func:`build_lane_factors`) may be supplied to reuse
    a precomputed min-fill order / lane tables across cutting-plane rounds."""
    agent_list = list(agent_list)
    if lane_factors is None:
        lane_factors, scopes = build_lane_factors(agent_list, cache)
    if order is None:
        if scopes is None:
            scopes = lane_scopes(cache, agent_list)
        order, _ = min_fill_order(agent_list, scopes)

    factors: List[_Factor] = [_Factor((a,), np.array([0.0, w[a]]))
                              for a in agent_list]
    factors.extend(lane_factors)

    # Bucket elimination over a flat factor list (<= n + n_lanes factors, so the
    # per-step rescan is negligible next to the 2^|bag| combine cost).
    records = []
    for x in order:
        bucket = [f for f in factors if x in f.scope]
        if not bucket:
            continue
        factors = [f for f in factors if x not in f.scope]
        prod = bucket[0]
        for f in bucket[1:]:
            prod = _combine(prod, f)
        reduced, rec = _maximize_out(prod, x)
        records.append(rec)
        factors.append(reduced)

    # every agent eliminated => all surviving factors are 0-d (empty-scope) consts
    total = float(sum(float(f.table) for f in factors))

    assignment: Dict[int, int] = {}
    for x, rest, argmax in reversed(records):
        if rest:
            idx = tuple(assignment.get(v, 0) for v in rest)
            assignment[x] = int(argmax[idx])
        else:
            assignment[x] = int(argmax)

    coalition = tuple(a for a in agent_list if assignment.get(a, 0))
    return total, coalition


def make_dp_separator():
    """Build a separation oracle for ``solve_subsidy_lexicographic_v2``'s
    ``separator`` hook. Returns one most-violated coalition per round (the DP
    finds the single global maximizer). The min-fill order and the lane factor
    tables (the costly 2^L hub tables) are cached for the current agent set, so
    they are built once per arrival and reused across all cutting-plane rounds;
    the cache holds a single entry (agent sets grow monotonically per arrival)."""
    state = {}

    def separator(agent_list, shapley, v, e_vals, generated, tol):
        agents = tuple(agent_list)
        if state.get("key") != agents:
            lane_factors, scopes = build_lane_factors(agents, v)
            order, _ = min_fill_order(agents, scopes)
            state.clear()
            state.update(key=agents, order=order, lane_factors=lane_factors)
        w = {a: shapley[a] - e_vals[a] for a in agents}
        viol, combo = separate_violation_dp(
            agents, w, v, order=state["order"],
            lane_factors=state["lane_factors"])
        if (viol > tol and 0 < len(combo) < len(agents)
                and frozenset(combo) not in generated):
            return [(viol, combo)]
        return []

    return separator
