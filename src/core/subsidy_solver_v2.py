"""Subsidy selection with lazy constraint generation (v2).

Same two-stage mechanism as ``src.core.subsidy_solver``: stage 1 minimizes
total subsidy E* over the stability + consistency polytope, stage 2 selects
the minimum-norm point on the minimum-subsidy face (min sum e_i^2 s.t.
sum e_i <= E* + tol).

Two modes:
  - mode="full": replicates the v1 full enumeration of all 2^n - 2 coalition
    constraints (parity reference).
  - mode="lazy": starts from non-negativity + consistency + singleton
    stability only; iteratively separates violated coalition constraints by
    enumeration over the cached cost function v, adds the most violated in
    batches, and re-solves until no violation remains. The stage-2 QP is
    re-separated as well (a QP solution can violate constraints not yet
    generated), looping until clean.

Both modes return ``(subsidies, stats)``. Timing convention in ``stats``:
``lp_time`` / ``qp_time`` include constraint-row construction plus solve
calls for the respective stage; ``separation_time`` covers the enumeration
scans only.
"""

import itertools
import os
import time
from multiprocessing import Pool

from src.core.cplex_env import CPLEX_PATH, import_cplex  # noqa: F401 (re-exported)

ABS_TOL = 1e-6
REL_TOL = 1e-9
SEPARATION_BATCH = 50  # most-violated coalition constraints added per round
OK_STATUSES = (1, 6, 101, 102)
PARALLEL_MIN_N = 16  # below this, pool overhead outweighs the parallel scan


def _silence(prob):
    for stream_setter in (
        prob.set_log_stream,
        prob.set_error_stream,
        prob.set_warning_stream,
        prob.set_results_stream,
    ):
        stream_setter(None)


def _apply_thread_cap(prob):
    """Pin CPLEX to DSFAP_CPLEX_THREADS threads when that env var is set.

    The timing reruns set it to 1 so that one run uses one core and CPU time
    agrees with wall-clock; unset (the default) leaves CPLEX's own choice."""
    cap = os.environ.get("DSFAP_CPLEX_THREADS")
    if cap:
        prob.parameters.threads.set(int(cap))


def _coalition_row(combo, idx, shapley, v, cplex):
    """Build one stability row: sum_{i in C} e_i >= sum_{i in C} phi_i - v(C)."""
    coalition = frozenset(combo)
    row = cplex.SparsePair(ind=[idx[a] for a in combo], val=[1.0] * len(combo))
    rhs = sum(shapley[a] for a in combo) - v[coalition]
    name = f"core_{'_'.join(str(a) for a in combo)}"
    return row, rhs, name


def _find_violated(agent_list, shapley, v, e_vals, generated, tol,
                   batch=SEPARATION_BATCH):
    """Separation by enumeration over the cached cost function.

    Scans all proper sub-coalitions not yet in ``generated`` and returns the
    ``batch`` most violated as (violation, combo) pairs, where
    violation = (sum_C phi_i - v(C)) - sum_C e_i > tol.
    """
    n = len(agent_list)
    violated = []
    for size in range(1, n):
        for combo in itertools.combinations(agent_list, size):
            coalition = frozenset(combo)
            if coalition in generated:
                continue
            slack = (sum(shapley[a] for a in combo) - v[coalition]
                     - sum(e_vals[a] for a in combo))
            if slack > tol:
                violated.append((slack, combo))
    violated.sort(key=lambda p: -p[0])
    return violated[:batch]


def _count_active(shapley, v, e_vals, generated, tol):
    """Count generated coalition constraints binding (|slack| <= tol)."""
    n_active = 0
    for coalition in generated:
        slack = (sum(shapley[a] for a in coalition) - v[coalition]
                 - sum(e_vals[a] for a in coalition))
        if abs(slack) <= tol:
            n_active += 1
    return n_active


# -- Parallel separation (opt-in, n_jobs > 1) -----------------------------
# The serial ``_find_violated`` scans all 2^n-2 coalitions single-threaded and
# caches every v(C) (~270 GB at n=30). The parallel path partitions the coalition
# *bitmask* range [1, 2^n-1) into balanced contiguous chunks; each worker builds
# its own LazyCoalitionCache from ``forwarders``, scans its chunk with
# ``cost_uncached`` (so only the bounded per-lane cache grows), and returns its
# locally most-violated constraints plus the CPU time it spent. The parent merges
# to the global top-batch -- identical to what the serial scan would feed the LP,
# so the optimum is unchanged (verified by parity at small n). Summing the
# per-worker CPU times gives the aggregate CPU time across all processes.

_SEP = {}  # per-worker state, populated by the pool initializer


def _sep_init(forwarders, agent_list, worker_precompute):
    from src.core.lazy_coalition import LazyCoalitionCache
    vw = LazyCoalitionCache(forwarders, threads=1, solver="ffd")
    if worker_precompute:
        vw.precompute_all()
    _SEP["v"] = vw
    _SEP["agent_list"] = agent_list


def _sep_chunk(args):
    """Scan a contiguous bitmask range; return (top-batch violated, cpu_time)."""
    lo, hi, shapley, e_vals, generated_masks, tol, batch = args
    vw = _SEP["v"]
    agent_list = _SEP["agent_list"]
    n = len(agent_list)
    t0 = time.process_time()
    local = []
    for m in range(lo, hi):
        if m in generated_masks:
            continue
        combo = tuple(agent_list[j] for j in range(n) if (m >> j) & 1)
        slack = (sum(shapley[a] for a in combo) - vw.cost_uncached(combo)
                 - sum(e_vals[a] for a in combo))
        if slack > tol:
            local.append((slack, combo))
    local.sort(key=lambda p: -p[0])
    return local[:batch], time.process_time() - t0


def _find_violated_parallel(pool, agent_list, idx, shapley, e_vals, generated,
                            tol, n_jobs, batch=SEPARATION_BATCH):
    """Parallel analogue of ``_find_violated``; returns (violated, cpu_time)."""
    n = len(agent_list)
    full = (1 << n) - 1  # full coalition mask (excluded); empty = 0 (excluded)
    gen_masks = set()
    for coalition in generated:
        msk = 0
        for a in coalition:
            msk |= 1 << idx[a]
        gen_masks.add(msk)

    total = full - 1  # masks 1 .. full-1
    chunk = max(1, (total + n_jobs - 1) // n_jobs)
    tasks, start = [], 1
    while start < full:
        end = min(start + chunk, full)
        tasks.append((start, end, shapley, e_vals, gen_masks, tol, batch))
        start = end

    merged, cpu = [], 0.0
    for local, c in pool.map(_sep_chunk, tasks):
        merged.extend(local)
        cpu += c
    merged.sort(key=lambda p: -p[0])
    return merged[:batch], cpu


def solve_subsidy_lexicographic_v2(agents, shapley, v, prev_alloc=None,
                                   mode="full", tol=1e-6, n_jobs=1,
                                   forwarders=None, worker_precompute=False,
                                   separator=None, trace=None, warm_start=None,
                                   two_stage=True):
    """Return minimum-total, minimum-norm subsidies plus solver statistics.

    Returns ``(subsidies, stats)`` where ``subsidies`` maps agent id to
    subsidy and ``stats`` records E_star, qp_total, stage timings (lp_time,
    qp_time, separation_time wall + separation_cpu_time aggregate-CPU),
    constraint counts (n_constraints_total, n_constraints_generated,
    n_constraints_active_at_optimum) and n_cg_iterations (separation rounds
    that added constraints; 0 in full mode).

    Both stages run their own separation loop, so n_cg_iterations is also split
    by stage: n_cg_iterations_lp / n_cg_iterations_qp (rounds) and
    n_cuts_added_lp / n_cuts_added_qp (coalition rows those rounds added).
    n_cg_iterations_lp + n_cg_iterations_qp == n_cg_iterations always; a nonzero
    QP count means the stage-2 QP moved to a point on the minimum-subsidy face
    that violated a coalition the LP never separated. In ``two_stage=False``
    mode the LP counters stay 0 (there is no stage 1).

    ``two_stage=False`` drops stage 1 and the ``sum e_i = E*`` budget row, i.e.
    minimizes sum e_i^2 directly over stability + consistency + non-negativity.
    This is a *different* mechanism, not a shortcut: without the budget row the
    optimum is the min-norm point of the whole polytope, which can have
    sum e_i > E* (it trades total subsidy for a smaller norm). Provided for the
    exp10 comparison; ``stats["E_star"]`` and ``stats["budget_gap"]`` are None
    in this mode, and ``lp_time`` is 0 with the initial row build charged to
    ``qp_time`` so the two modes' timings stay comparable.

    Parallel separation (opt-in; lazy mode only): pass ``n_jobs > 1`` and the
    scenario ``forwarders`` to scan the 2^n-2 coalitions across ``n_jobs``
    worker processes (each rebuilds a cost cache from ``forwarders``). Returns
    the identical optimum as the serial scan (same global top-batch). Defaults
    (``n_jobs=1``) preserve the original serial behavior. ``worker_precompute``
    forces each worker to ``precompute_all`` its per-lane cache up front (worth
    it only for sparse lane structures; leave False to fill lazily).
    """
    if mode not in ("full", "lazy"):
        raise ValueError(f"unknown mode: {mode!r}")
    cplex = import_cplex()

    agent_list = sorted(agents)
    n = len(agent_list)
    idx = {a: i for i, a in enumerate(agent_list)}

    stats = {
        "mode": mode,
        "two_stage": two_stage,
        "n_agents": n,
        "lp_time": 0.0,
        "qp_time": 0.0,
        "separation_time": 0.0,       # wall-clock spent in separation
        "separation_cpu_time": 0.0,   # aggregate CPU across all workers (n_jobs)
        "n_jobs": n_jobs,
        "n_constraints_total": 2 ** n - 2,
        "n_constraints_generated": 0,
        "n_constraints_active_at_optimum": 0,
        "n_cg_iterations": 0,
        # stage split of n_cg_iterations (they sum to it) and the rows added
        "n_cg_iterations_lp": 0,
        "n_cg_iterations_qp": 0,
        "n_cuts_added_lp": 0,
        "n_cuts_added_qp": 0,
    }

    # Opt-in parallel separation. Requires the forwarder list to rebuild a cost
    # cache inside each worker. n_jobs=1 (or small n / full mode) => serial path,
    # so exp5's behavior is unchanged.
    use_parallel = (mode == "lazy" and n_jobs and n_jobs > 1
                    and n >= PARALLEL_MIN_N and forwarders is not None)
    pool = (Pool(processes=min(n_jobs, os.cpu_count() or 1),
                 initializer=_sep_init,
                 initargs=(forwarders, agent_list, worker_precompute))
            if use_parallel else None)

    def _separate(e_vals, stage):
        """Run one separation round; update wall + aggregate-CPU stats.

        ``separator`` (opt-in) replaces the enumeration scan with a custom
        oracle ``separator(agent_list, shapley, v, e_vals, generated, tol)`` ->
        list of ``(slack, combo)``; e.g. the lane-factor DP in
        ``src.core.separation_dp``. The optimum is unchanged provided the oracle
        returns a violated coalition whenever one exists (exact separation).

        ``trace`` (opt-in) receives a per-round record so callers can export a
        human-readable log of the cutting-plane process; it does not affect the
        solve."""
        t_sep = time.perf_counter()
        if separator is not None:
            c0 = time.process_time()
            violated = separator(agent_list, shapley, v, e_vals, generated, tol)
            cpu = time.process_time() - c0
        elif use_parallel:
            violated, cpu = _find_violated_parallel(
                pool, agent_list, idx, shapley, e_vals, generated, tol, n_jobs)
        else:
            c0 = time.process_time()
            violated = _find_violated(agent_list, shapley, v, e_vals,
                                      generated, tol)
            cpu = time.process_time() - c0
        stats["separation_time"] += time.perf_counter() - t_sep
        stats["separation_cpu_time"] += cpu
        if trace is not None:
            trace({"event": "separate", "stage": stage,
                   "round": stats["n_cg_iterations"] + 1,
                   "e_sum": sum(e_vals.values()),
                   "n_generated_before": len(generated),
                   "violated": list(violated)})
        return violated

    # Coalition constraints currently in the model, plus their row data
    # (kept so the stage-2 QP can be rebuilt from the accumulated set).
    generated = set()
    core_rows, core_rhs, core_names = [], [], []

    def _add_coalition(combo):
        row, r, name = _coalition_row(combo, idx, shapley, v, cplex)
        core_rows.append(row)
        core_rhs.append(r)
        core_names.append(name)
        generated.add(frozenset(combo))
        return row, r, name

    # -- Initial constraint set --
    t_mark = time.perf_counter()
    if mode == "full":
        for size in range(1, n):
            for combo in itertools.combinations(agent_list, size):
                _add_coalition(combo)
    elif n >= 2:
        for a in agent_list:  # singleton stability
            _add_coalition((a,))
        if warm_start:        # carried-forward cut pool (warm-started sweep)
            for combo in warm_start:
                c = tuple(sorted(combo))
                if 0 < len(c) < n and frozenset(c) not in generated:
                    _add_coalition(c)

    # Temporal consistency for agents that were already present.
    cons_rows, cons_rhs, cons_names = [], [], []
    if prev_alloc:
        for agent in agent_list:
            if agent in prev_alloc:
                cons_rows.append(cplex.SparsePair(ind=[idx[agent]], val=[1.0]))
                cons_rhs.append(shapley[agent] - prev_alloc[agent])
                cons_names.append(f"consist_{agent}")

    if trace is not None:
        trace({"event": "init", "mode": mode, "n_agents": n,
               "n_singletons": len(generated), "n_consistency": len(cons_rows),
               "n_constraints_total": stats["n_constraints_total"]})

    # -- Stage 1: LP, min total subsidy --
    if two_stage:
        lp = cplex.Cplex()
        _silence(lp)
        _apply_thread_cap(lp)
        lp.variables.add(
            names=[f"e_{i}" for i in range(n)],
            obj=[1.0] * n,
            lb=[0.0] * n,
            ub=[cplex.infinity] * n,
        )
        lp.objective.set_sense(lp.objective.sense.minimize)
        rows = core_rows + cons_rows
        if rows:
            lp.linear_constraints.add(
                lin_expr=rows,
                senses=["G"] * len(rows),
                rhs=core_rhs + cons_rhs,
                names=core_names + cons_names,
            )

        while True:
            lp.solve()
            if lp.solution.get_status() not in OK_STATUSES:
                raise RuntimeError(f"CPLEX LP failed: {lp.solution.get_status_string()}")
            stats["lp_time"] += time.perf_counter() - t_mark
            if mode == "full":
                break
            sol = lp.solution.get_values()
            e_vals = {a: sol[idx[a]] for a in agent_list}
            violated = _separate(e_vals, "LP")
            if not violated:
                break
            stats["n_cg_iterations"] += 1
            stats["n_cg_iterations_lp"] += 1
            stats["n_cuts_added_lp"] += len(violated)
            t_mark = time.perf_counter()
            new_rows, new_rhs, new_names = [], [], []
            for _, combo in violated:
                row, r, name = _add_coalition(combo)
                new_rows.append(row)
                new_rhs.append(r)
                new_names.append(name)
            lp.linear_constraints.add(
                lin_expr=new_rows,
                senses=["G"] * len(new_rows),
                rhs=new_rhs,
                names=new_names,
            )

        e_star = lp.solution.get_objective_value()
    else:
        # QP-only: no minimum-subsidy face to select over. ``t_mark`` is left
        # where the initial row build started, so that build lands in qp_time.
        e_star = None

    # -- Stage 2: QP, min sum e_i^2 (on the minimum-subsidy face iff two_stage) --
    if two_stage:
        t_mark = time.perf_counter()
    qp = cplex.Cplex()
    _silence(qp)
    _apply_thread_cap(qp)
    qp.variables.add(
        names=[f"e_{i}" for i in range(n)],
        lb=[0.0] * n,
        ub=[cplex.infinity] * n,
    )
    qp.objective.set_sense(qp.objective.sense.minimize)
    qp.objective.set_quadratic_coefficients([(i, i, 2.0) for i in range(n)])

    qp_rows = core_rows + cons_rows
    qp_senses = ["G"] * len(qp_rows)
    qp_rhs = core_rhs + cons_rhs
    qp_names = core_names + cons_names
    if two_stage:
        qp_rows.append(cplex.SparsePair(ind=list(range(n)), val=[1.0] * n))
        qp_senses.append("L")
        qp_rhs.append(e_star + ABS_TOL + REL_TOL * abs(e_star))
        qp_names.append("budget_Estar")
    qp.linear_constraints.add(
        lin_expr=qp_rows,
        senses=qp_senses,
        rhs=qp_rhs,
        names=qp_names,
    )

    while True:
        qp.solve()
        if qp.solution.get_status() not in OK_STATUSES:
            raise RuntimeError(f"CPLEX QP failed: {qp.solution.get_status_string()}")
        stats["qp_time"] += time.perf_counter() - t_mark
        sol = qp.solution.get_values()
        e_vals = {a: sol[idx[a]] for a in agent_list}
        if mode == "full":
            break
        violated = _separate(e_vals, "QP")
        if not violated:
            break
        stats["n_cg_iterations"] += 1
        stats["n_cg_iterations_qp"] += 1
        stats["n_cuts_added_qp"] += len(violated)
        t_mark = time.perf_counter()
        new_rows, new_rhs, new_names = [], [], []
        for _, combo in violated:
            row, r, name = _add_coalition(combo)
            new_rows.append(row)
            new_rhs.append(r)
            new_names.append(name)
        qp.linear_constraints.add(
            lin_expr=new_rows,
            senses=["G"] * len(new_rows),
            rhs=new_rhs,
            names=new_names,
        )

    if pool is not None:
        pool.close()
        pool.join()

    subsidies = {agent: max(0.0, e_vals[agent]) for agent in agent_list}
    qp_total = sum(subsidies.values())
    stats["E_star"] = e_star
    stats["qp_total"] = qp_total
    stats["budget_gap"] = None if e_star is None else qp_total - e_star
    stats["n_constraints_generated"] = len(generated)
    stats["n_constraints_active_at_optimum"] = _count_active(
        shapley, v, e_vals, generated, tol)
    stats["generated"] = set(generated)   # the coalition set (for warm-starting)
    return subsidies, stats


def verify_parity(agents, shapley, v, prev_alloc=None, tol=1e-6):
    """Run both modes on the same instance and report the gaps.

    Returns a dict with ``e_star_gap``, ``qp_total_gap``,
    ``max_subsidy_gap`` (max per-agent |e_full - e_lazy|), plus the
    subsidies and stats of each mode for downstream reporting.
    """
    full_sub, full_stats = solve_subsidy_lexicographic_v2(
        agents, shapley, v, prev_alloc, mode="full", tol=tol)
    lazy_sub, lazy_stats = solve_subsidy_lexicographic_v2(
        agents, shapley, v, prev_alloc, mode="lazy", tol=tol)
    max_gap = max(
        (abs(full_sub[a] - lazy_sub[a]) for a in full_sub), default=0.0)
    return {
        "e_star_gap": abs(full_stats["E_star"] - lazy_stats["E_star"]),
        "qp_total_gap": abs(full_stats["qp_total"] - lazy_stats["qp_total"]),
        "max_subsidy_gap": max_gap,
        "full_subsidies": full_sub,
        "lazy_subsidies": lazy_sub,
        "full_stats": full_stats,
        "lazy_stats": lazy_stats,
    }
