"""
Decomposed Shapley value via per-tradelane additivity.

The characteristic cost is a sum of per-lane subgames:

    v(C) = sum_l cost_l(C & F_l)

where F_l is the set of forwarders on lane l. A forwarder off lane l is a
*null player* in that lane's subgame, so by the additivity (linearity) axiom of
the Shapley value:

    phi_i(v) = sum_l phi_i(v_l),    with  phi_i(v_l) = 0  for  i not in F_l.

Each per-lane Shapley value is computed over only the agents present on that
lane, costing 2^|F_l| coalitions instead of 2^n. With m lanes and maximum
per-lane size L = max_l |F_l|, a full recompute is O(m * L * 2^L) -- exponential
only in L, not in n. This is the exact algorithm; for a lane whose active
membership exceeds ``l_max`` we fall back to Monte-Carlo permutation sampling
*within that lane only*, confining any approximation error to oversized lanes.

The per-lane cost function cost_l(...) is read from a ``LazyCoalitionCache`` via
its ``lanes`` / ``lane_agents`` / ``lane_cost`` accessors, so coalition costs
are computed once and reused.

This module needs no CPLEX and is validated against the global subset-enumeration
Shapley (``shapley_from_scratch``, below) at small n.
"""

import math
import random
import itertools
from typing import Callable, Dict, FrozenSet, Iterable, List, Tuple


# -- Reference: global (non-decomposed) Shapley, for validation -------------
# Naive O(n*2^n) subset-enumeration baseline. Used only to check the decomposed
# algorithm above against ground truth at small n (see check_shapley_parity in
# exp3_v3.py and the naive-vs-decomposed panel in exp6_shapley_scaling_v2.py) --
# not part of the decomposed algorithm itself.

def shapley_from_scratch(
    agent: int, agents: FrozenSet[int], v,
) -> Tuple[float, Dict[int, float]]:
    n = len(agents)
    others = agents - {agent}
    Z = {}
    for k in range(n):
        z_val = 0.0
        for C in itertools.combinations(sorted(others), k):
            C_set = frozenset(C)
            z_val += v[C_set | {agent}] - v[C_set]
        Z[k] = z_val
    phi = sum(
        math.factorial(k) * math.factorial(n - 1 - k) / math.factorial(n) * Z[k]
        for k in range(n)
    )
    return phi, Z


def _exact_lane_shapley(members: List[int],
                        cost_fn: Callable[[frozenset], float]) -> Dict[int, float]:
    """Exact Shapley values of a single lane's subgame by subset enumeration.

    ``members`` are the agents present on the lane (and currently active);
    ``cost_fn(S)`` returns cost_l(S) for a frozenset S subseteq members.
    """
    m = len(members)
    phi = {i: 0.0 for i in members}
    if m == 0:
        return phi
    if m == 1:
        (i,) = members
        phi[i] = cost_fn(frozenset(members))
        return phi

    fact = [math.factorial(k) for k in range(m + 1)]
    denom = fact[m]
    # weight for a coalition S of size k (excluding the agent being added)
    weight = [fact[k] * fact[m - 1 - k] / denom for k in range(m)]

    for i in members:
        others = [j for j in members if j != i]
        acc = 0.0
        for k in range(m):
            w = weight[k]
            for combo in itertools.combinations(others, k):
                S = frozenset(combo)
                acc += w * (cost_fn(S | {i}) - cost_fn(S))
        phi[i] = acc
    return phi


def _mc_lane_shapley(members: List[int],
                     cost_fn: Callable[[frozenset], float],
                     n_samples: int, rng: random.Random) -> Dict[int, float]:
    """Monte-Carlo permutation estimate of a single lane's Shapley values.

    Used only when |members| exceeds ``l_max``. Averages each agent's marginal
    contribution over ``n_samples`` random arrival orders within the lane.
    """
    members = list(members)
    phi = {i: 0.0 for i in members}
    if not members:
        return phi
    for _ in range(n_samples):
        perm = members[:]
        rng.shuffle(perm)
        prefix = frozenset()
        prev_cost = 0.0  # cost_l({}) = 0
        for agent in perm:
            prefix = prefix | {agent}
            c = cost_fn(prefix)
            phi[agent] += c - prev_cost
            prev_cost = c
    for i in members:
        phi[i] /= n_samples
    return phi


def _lane_shapley(members: List[int], cost_fn, l_max: int,
                  mc_samples: int, rng: random.Random):
    """Dispatch to exact or MC per-lane Shapley; returns (phi, used_mc)."""
    if len(members) <= l_max:
        return _exact_lane_shapley(members, cost_fn), False
    return _mc_lane_shapley(members, cost_fn, mc_samples, rng), True


def shapley_all(agents: Iterable[int], cache, l_max: int = 20,
                mc_samples: int = 2000, seed: int = 0):
    """Decomposed Shapley values for ``agents`` under cost function ``cache``.

    Returns ``(phi, info)`` where ``phi`` maps agent -> Shapley value and
    ``info`` reports ``max_lane_size`` (the L that governs cost),
    ``lanes_exact`` / ``lanes_mc`` counts and the list of MC lanes.
    """
    active = frozenset(agents)
    phi = {i: 0.0 for i in active}
    info = {"max_lane_size": 0, "lanes_exact": 0, "lanes_mc": 0, "mc_lanes": []}
    rng = random.Random(seed)

    for tl in sorted(cache.lanes):   # stable order: the MC branch shares rng
        members = sorted(cache.lane_agents(tl) & active)
        m = len(members)
        if m == 0:
            continue
        info["max_lane_size"] = max(info["max_lane_size"], m)

        def cost_fn(S, _tl=tl):
            return cache.lane_cost(_tl, S)

        lane_phi, used_mc = _lane_shapley(members, cost_fn, l_max,
                                          mc_samples, rng)
        if used_mc:
            info["lanes_mc"] += 1
            info["mc_lanes"].append((tl, m))
        else:
            info["lanes_exact"] += 1
        for i, val in lane_phi.items():
            phi[i] += val

    return phi, info


class ShapleyDecomposer:
    """Incremental decomposed Shapley for sequential arrivals.

    Holds per-lane Shapley values. When agent ``j`` arrives, only the lanes
    ``j`` operates on change membership, so only those lanes are recomputed
    (mirrors ``LazyCoalitionCache.precompute_step``). Per-arrival cost is
    the sum, over each lane l that j operates on, of |F_l & N_t| * 2^|F_l & N_t|.
    """

    def __init__(self, cache, l_max: int = 20, mc_samples: int = 2000,
                 seed: int = 0):
        self.cache = cache
        self.l_max = l_max
        self.mc_samples = mc_samples
        self.rng = random.Random(seed)
        self.active = set()
        self.lane_phi: Dict[str, Dict[int, float]] = {}
        self.mc_lanes = set()

    def add_agent(self, j: int) -> Dict[int, float]:
        """Add agent ``j`` and return current Shapley values for all active agents."""
        self.active.add(j)
        # sorted(): cache.lanes is a set, so its iteration order varies with the
        # process hash seed. The Monte-Carlo branch draws from the shared
        # self.rng, so an unstable lane order makes phi non-reproducible across
        # runs at the same seed (dense structures only -- exact lanes just sum).
        for tl in sorted(self.cache.lanes):
            if j not in self.cache.lane_agents(tl):
                continue
            members = sorted(self.cache.lane_agents(tl) & self.active)

            def cost_fn(S, _tl=tl):
                return self.cache.lane_cost(_tl, S)

            lane_phi, used_mc = _lane_shapley(members, cost_fn, self.l_max,
                                              self.mc_samples, self.rng)
            self.lane_phi[tl] = lane_phi
            if used_mc:
                self.mc_lanes.add(tl)
            else:
                self.mc_lanes.discard(tl)
        return self.values()

    def values(self) -> Dict[int, float]:
        phi = {i: 0.0 for i in self.active}
        for lane_map in self.lane_phi.values():
            for i, val in lane_map.items():
                phi[i] += val
        return phi

    @property
    def max_lane_size(self) -> int:
        return max((len(self.cache.lane_agents(tl) & self.active)
                    for tl in self.cache.lanes), default=0)
