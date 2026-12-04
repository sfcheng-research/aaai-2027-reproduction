"""
Per-tradelane decomposed coalition cost cache.

Exploits the structure: v(C) = sum_tl cost_tl(C & agents_on_tl)

Instead of computing v(C) for all 2^n coalitions (1,048,575 for n=20),
we cache cost_tl(S) per tradelane for each subset S of agents on that TL.

For the 20FF scenario with 15 tradelanes:
  - Hub TLs (8-9 agents each): 256-512 subsets per TL
  - Niche TLs (2 agents each): 4 subsets per TL
  - Total: ~1,832 per-TL FFD calls (vs 1,048,575 full coalition solves)

Once built, any v(C) is computed via ~15 array lookups + a sum: O(1).
"""

import os
import resource
import time
import itertools
from collections import defaultdict
from multiprocessing import Pool
from typing import Dict, List, FrozenSet, Set, Tuple

import numpy as np

from src.core.ffcp_solver import Forwarder, _ffd_count, CAPACITY


def _subset_cost(shipments: List[int], box_costs: List[float]) -> float:
    """cost_tl(S) from the pooled shipments and pooled (unsorted) box costs of
    the subset S: FFD bin count, then the cheapest boxes. Pure function shared
    by the in-process path and the parallel table build, so both give the same
    numbers (FFD sorts sizes and box costs are sorted, so input order is
    irrelevant)."""
    if not shipments:
        return 0.0
    n_needed = _ffd_count(shipments, CAPACITY)
    box_costs = sorted(box_costs)
    if len(box_costs) < n_needed:
        raise ValueError(
            f"Infeasible: needs {n_needed} containers but only "
            f"{len(box_costs)} available")
    return sum(box_costs[:n_needed])


def _build_chunk(args):
    """Worker for the parallel table build: entries ``start..stop`` of one
    lane's bitmask-indexed table. ``ship[k]`` / ``boxes[k]`` are the k-th lane
    member's shipment volumes / expanded box costs (bit k <-> member k)."""
    ship, boxes, start, stop = args
    out = np.empty(stop - start)
    for m in range(start, stop):
        shipments, box_costs = [], []
        k, mm = 0, m
        while mm:
            if mm & 1:
                shipments.extend(ship[k])
                box_costs.extend(boxes[k])
            mm >>= 1
            k += 1
        out[m - start] = _subset_cost(shipments, box_costs)
    return start, out


class LazyCoalitionCache:
    """
    Dict-like cache for coalition costs using per-tradelane decomposition.

    v(C) = sum_tl cost_tl(C & agents_on_tl)

    Per-TL cache stores cost_tl(S) for each subset S of agents present on TL.
    When a new agent arrives, only their TLs need new entries computed.
    """

    def __init__(self, forwarders: List[Forwarder], threads: int,
                 solver: str = "arcflow"):
        self._forwarders = forwarders
        self._threads = threads
        self._solver = solver  # kept for interface compat; per-TL always uses FFD

        # Per-TL data: precomputed from forwarders
        # tl -> set of agent indices present on this TL
        self._tl_agents: Dict[str, Set[int]] = defaultdict(set)
        # tl -> agent_idx -> list of shipment volumes
        self._tl_shipments: Dict[str, Dict[int, List[int]]] = defaultdict(dict)
        # tl -> agent_idx -> list of (cost, num_boxes)
        self._tl_services: Dict[str, Dict[int, List[Tuple[float, int]]]] = defaultdict(dict)
        # All TLs across all forwarders
        self._all_tls: Set[str] = set()

        self._build_tl_index()

        # Per-TL cost cache as a bitmask-indexed array: for each tradelane, a
        # flat ``float64`` array of length 2^|F_tl| where the entry at index
        # ``m`` holds cost_tl(S) for the subset S whose membership bitmask is m
        # (bit k <-> the k-th agent of the lane). NaN marks "not yet computed".
        # This replaces a frozenset->float dict (~hundreds of bytes/entry) with
        # 8 bytes/entry, so the memory wall (2^L) moves up several units of L.
        self._tl_members: Dict[str, List[int]] = {
            tl: sorted(self._tl_agents[tl]) for tl in self._all_tls
        }
        self._tl_bitpos: Dict[str, Dict[int, int]] = {
            tl: {a: k for k, a in enumerate(self._tl_members[tl])}
            for tl in self._all_tls
        }
        self._tl_costs: Dict[str, np.ndarray] = {}
        for tl in self._all_tls:
            arr = np.full(1 << len(self._tl_members[tl]), np.nan)
            arr[0] = 0.0  # the empty subset costs nothing
            self._tl_costs[tl] = arr

        # Coalition-level cache for v(C) lookups (avoids recomputing sums)
        self._cache: Dict[FrozenSet[int], float] = {frozenset(): 0.0}

        # Tracking
        self._step_times: Dict[int, float] = {}
        self._step_counts: Dict[int, int] = {}
        self._tl_entries_computed = 0
        self._call_times: List[float] = []

    def _build_tl_index(self):
        """Index which agents operate on which tradelanes."""
        for idx, fwd in enumerate(self._forwarders):
            for tl, vols in fwd.shipments.items():
                self._tl_agents[tl].add(idx)
                self._tl_shipments[tl][idx] = vols
                self._all_tls.add(tl)
            for tl, svcs in fwd.services.items():
                self._tl_agents[tl].add(idx)
                self._all_tls.add(tl)
                if idx not in self._tl_services[tl]:
                    self._tl_services[tl][idx] = []
                for svc in svcs:
                    self._tl_services[tl][idx].append((svc.cost, svc.num_boxes))

    def _compute_tl_cost(self, tl: str, agent_subset: FrozenSet[int]) -> float:
        """Compute cost on a single tradelane for a subset of agents."""
        if not agent_subset:
            return 0.0

        # Pool shipments and box services from agents in subset
        shipments, all_box_costs = [], []
        for a in agent_subset:
            if a in self._tl_shipments[tl]:
                shipments.extend(self._tl_shipments[tl][a])
            if a in self._tl_services[tl]:
                for cost, count in self._tl_services[tl][a]:
                    all_box_costs.extend([cost] * count)
        try:
            return _subset_cost(shipments, all_box_costs)
        except ValueError as exc:
            raise ValueError(
                f"Infeasible: tradelane {tl} for agents {agent_subset}: {exc}"
            ) from exc

    def _bitmask(self, tl: str, agent_subset) -> int:
        """Membership bitmask of ``agent_subset`` within tradelane ``tl`` (bit k
        set iff the lane's k-th agent is in the subset). Agents not on the lane
        are ignored."""
        pos = self._tl_bitpos[tl]
        m = 0
        for a in agent_subset:
            bp = pos.get(a)
            if bp is not None:
                m |= 1 << bp
        return m

    def _ensure_tl_entry(self, tl: str, agent_subset) -> int:
        """Ensure the cost for ``agent_subset`` on ``tl`` is computed; return its
        bitmask index into ``self._tl_costs[tl]``."""
        m = self._bitmask(tl, agent_subset)
        arr = self._tl_costs[tl]
        if arr[m] != arr[m]:  # NaN => not yet computed
            arr[m] = self._compute_tl_cost(tl, agent_subset)
            self._tl_entries_computed += 1
        return m

    def _compute_coalition(self, coalition: FrozenSet[int]) -> float:
        """Compute v(C) = sum_tl cost_tl(C & agents_on_tl) from per-TL cache."""
        total = 0.0
        for tl in self._all_tls:
            # Intersect coalition with agents on this TL
            tl_subset = coalition & self._tl_agents[tl]
            m = self._ensure_tl_entry(tl, tl_subset)
            total += self._tl_costs[tl][m]
        return float(total)

    def __getitem__(self, coalition: FrozenSet[int]) -> float:
        if coalition not in self._cache:
            t0 = time.time()
            self._cache[coalition] = self._compute_coalition(coalition)
            self._call_times.append(time.time() - t0)
        return self._cache[coalition]

    def cost_uncached(self, coalition) -> float:
        """v(C) via the per-tradelane cache WITHOUT storing the full-coalition
        entry in ``self._cache``.

        Scanning all 2^n coalitions (the subsidy separation) would otherwise
        cache 2^n frozensets (~270 GB at n=30). This computes the same value
        from the per-lane cache (which stays bounded -- sum_l 2^|F_l|), so memory
        is bounded when separating at large n / inside parallel workers.
        """
        return self._compute_coalition(frozenset(coalition))

    def __contains__(self, coalition: FrozenSet[int]) -> bool:
        return coalition in self._cache

    def precompute_step(self, step: int, current_agents: FrozenSet[int],
                        new_agent: int) -> float:
        """
        Precompute per-TL cache entries for the new agent's tradelanes.

        Only TLs where the new agent operates need new entries.
        For each such TL, enumerate subsets of current agents on that TL
        that include the new agent.

        This replaces the old approach of computing 2^t full coalition values.
        """
        t0 = time.time()
        new_entries = 0

        # For each TL where the new agent is present
        for tl in self._all_tls:
            if new_agent not in self._tl_agents[tl]:
                continue

            # Current agents on this TL (including new agent)
            tl_current = current_agents & self._tl_agents[tl]
            # Others on this TL (excluding new agent)
            tl_others = sorted(tl_current - {new_agent})

            # Enumerate all subsets of tl_others, add new_agent to each
            arr = self._tl_costs[tl]
            for size in range(len(tl_others) + 1):
                for combo in itertools.combinations(tl_others, size):
                    subset = frozenset(combo) | {new_agent}
                    m = self._bitmask(tl, subset)
                    if arr[m] != arr[m]:  # NaN => not yet computed
                        arr[m] = self._compute_tl_cost(tl, subset)
                        new_entries += 1

        # Also ensure the new agent's singleton TL entries exist
        # (subsets without new_agent were computed in prior steps)

        elapsed = time.time() - t0
        self._step_times[step] = elapsed
        self._step_counts[step] = new_entries
        self._tl_entries_computed += new_entries
        return elapsed

    def precompute_all(self, all_coalitions=None, workers: int = 1,
                       chunk: int = 1 << 16) -> None:
        """Precompute ALL per-TL entries for all tradelanes.

        ``workers > 1`` fills each lane's table in ``chunk``-sized mask ranges
        on a process pool (the packings are independent). The result is the
        same table as the serial path; ``self.build_stats`` then records the
        wall time, the children's CPU time and the entries built."""
        if workers <= 1:
            for tl in self._all_tls:
                members = self._tl_members[tl]
                arr = self._tl_costs[tl]
                for m in range(1 << len(members)):
                    if arr[m] != arr[m]:  # NaN => not yet computed
                        subset = [members[k] for k in range(len(members))
                                  if (m >> k) & 1]
                        arr[m] = self._compute_tl_cost(tl, subset)
                        self._tl_entries_computed += 1
            return

        t0 = time.perf_counter()
        cpu0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        entries, per_lane = 0, {}
        with Pool(processes=workers) as pool:
            for tl in sorted(self._all_tls):
                members = self._tl_members[tl]
                arr = self._tl_costs[tl]
                size = 1 << len(members)
                if not np.isnan(arr).any():
                    continue
                ship = [list(self._tl_shipments[tl].get(a, [])) for a in members]
                boxes = [[c for c, cnt in self._tl_services[tl].get(a, [])
                          for _ in range(cnt)] for a in members]
                tasks = ((ship, boxes, s, min(s + chunk, size))
                         for s in range(0, size, chunk))
                for start, out in pool.imap_unordered(_build_chunk, tasks):
                    arr[start:start + len(out)] = out
                per_lane[tl] = size
                entries += size
        cpu1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        self._tl_entries_computed += entries
        self.build_stats = {
            "workers": workers, "chunk": chunk, "entries": entries,
            "per_lane": per_lane,
            "wall_s": time.perf_counter() - t0,
            "children_cpu_s": (cpu1.ru_utime - cpu0.ru_utime
                               + cpu1.ru_stime - cpu0.ru_stime),
        }

    # -- Lane tables on disk (one .npy per lane) ------------------------------

    def save_tables(self, directory: str) -> None:
        """Write every lane's table to ``directory/<lane>.npy``."""
        os.makedirs(directory, exist_ok=True)
        for tl, arr in self._tl_costs.items():
            np.save(os.path.join(directory, f"{tl}.npy"), arr)

    def load_tables(self, directory: str) -> None:
        """Load lane tables written by :meth:`save_tables` for the same
        forwarders (shapes are checked; values are not recomputed)."""
        for tl in self._all_tls:
            arr = np.load(os.path.join(directory, f"{tl}.npy"))
            if arr.shape != self._tl_costs[tl].shape:
                raise ValueError(f"lane {tl}: table shape {arr.shape} != "
                                 f"{self._tl_costs[tl].shape}")
            self._tl_costs[tl] = arr
        self._cache = {frozenset(): 0.0}

    def lane_factor_table(self, tl: str, scope) -> np.ndarray:
        """``-cost_tl`` over the active members ``scope`` (a sorted tuple of
        agent ids on ``tl``) as a ``(2,)*len(scope)`` array whose axis k is
        agent ``scope[k]`` (index 1 = present), inactive members fixed absent.
        A reshaped, transposed, indexed view of the lane's bitmask-indexed
        table, so no per-entry Python work; ``None`` if any needed entry is
        still uncomputed (the caller then falls back to ``lane_cost``)."""
        members = self._tl_members[tl]
        L = len(members)
        pos = self._tl_bitpos[tl]
        # C-order reshape puts bit L-1 on axis 0; reverse so axis k <-> bit k.
        full = self._tl_costs[tl].reshape((2,) * L).transpose(range(L - 1, -1, -1))
        index = [0] * L
        for a in scope:
            index[pos[a]] = slice(None)
        view = full[tuple(index)]
        if np.isnan(view).any():
            return None
        return -view

    @property
    def num_computed(self) -> int:
        """Total per-TL entries computed (non-NaN), for reporting."""
        return sum(int(np.count_nonzero(~np.isnan(arr)))
                   for arr in self._tl_costs.values())

    @property
    def num_coalition_lookups(self) -> int:
        """Number of coalition-level v(C) values cached."""
        return len(self._cache)

    @property
    def total_compute_time(self) -> float:
        return sum(self._call_times)

    @property
    def tl_cache_stats(self) -> Dict[str, int]:
        """Per-TL computed-entry counts (non-NaN)."""
        return {tl: int(np.count_nonzero(~np.isnan(arr)))
                for tl, arr in self._tl_costs.items()}

    # -- Public per-lane accessors --
    # Used by the decomposed Shapley and the per-lane separation oracle to
    # exploit the structure v(C) = sum_tl cost_tl(C & agents_on_tl) directly,
    # not just for v(C) lookups.

    @property
    def lanes(self) -> Set[str]:
        """All tradelane ids (read-only view)."""
        return self._all_tls

    def lane_agents(self, tl: str) -> FrozenSet[int]:
        """Agent indices operating on tradelane ``tl``."""
        return frozenset(self._tl_agents.get(tl, ()))

    def lane_cost(self, tl: str, agent_subset) -> float:
        """cost_tl(S) for a subset S of agents on ``tl`` (computed + cached)."""
        m = self._ensure_tl_entry(tl, agent_subset)
        return float(self._tl_costs[tl][m])
