"""Check the zero-cap-excess implication and count arrivals requiring cuts in enumerated small games."""
import itertools, random, sys
from src.core.ffcp_solver import _ffd_count
from src.core.subsidy_solver_v2 import solve_subsidy_lexicographic_v2

CAP = 30

def make_game(rng, n, n_lanes):
    ships = {}  # (agent, lane) -> list of volumes
    svc = {}    # (agent, lane) -> list of container costs
    for a in range(n):
        lanes = rng.sample(range(n_lanes), min(n_lanes, rng.choice([1, 1, 2])))
        rate = rng.uniform(500, 1250)
        for l in lanes:
            vols = [rng.randint(1, 29) for _ in range(rng.randint(1, 3))]
            ships[(a, l)] = vols
            svc[(a, l)] = [rate * rng.uniform(0.95, 1.05) for _ in vols]
    def v(S):
        tot = 0.0
        for l in range(n_lanes):
            vols, costs = [], []
            for a in S:
                vols += ships.get((a, l), [])
                costs += svc.get((a, l), [])
            if vols:
                k = _ffd_count(vols, CAP)
                tot += sum(sorted(costs)[:k])
        return tot
    return v

def subsets(N):
    for r in range(len(N) + 1):
        for c in itertools.combinations(N, r):
            yield frozenset(c)

def shapley(N, vd):
    n = len(N); from math import factorial
    phi = {}
    for i in N:
        others = [a for a in N if a != i]; s = 0.0
        for S in subsets(others):
            w = factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n)
            s += w * (vd[S | {i}] - vd[S])
        phi[i] = s
    return phi

rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
n_inst = int(sys.argv[2]) if len(sys.argv) > 2 else 300
stats = dict(arrivals=0, star=0, star_caps=0, star_caps_violate=0,
             star_caps_with_cuts=0, star_nocaps=0, star_nocaps_rise=0,
             max_excess=0.0)
for inst in range(n_inst):
    n = rng.randint(3, 6); n_lanes = rng.randint(1, 3)
    v = make_game(rng, n, n_lanes)
    order = list(range(n)); rng.shuffle(order)
    prev = None; prev_e = None
    for t in range(1, n + 1):
        N = order[:t]
        vd = {S: v(S) for S in subsets(N)}
        phi = shapley(N, vd)
        e, st = solve_subsidy_lexicographic_v2(N, phi, vd, prev, mode="lazy")
        x = {i: phi[i] - e[i] for i in N}
        if t >= 2:
            stats["arrivals"] += 1
            inc = order[:t - 1]; f = order[t - 1]
            mu = lambda A: vd[A | {f}] - vd[A]
            Ninc = frozenset(inc)
            scale = max(1.0, vd[frozenset(N)])
            tol = 1e-6 * scale
            star = all(mu(Ninc) - mu(C) <= (vd[C] - sum(prev[i] for i in C)) + tol
                       for C in subsets(inc))
            caps = (all(prev[i] <= phi[i] + tol for i in inc)
                    and mu(Ninc) <= phi[f] + tol)
            E_prev = sum(prev_e.values())
            cuts = st["n_cg_iterations"] > 0
            if star:
                stats["star"] += 1
                if caps:
                    stats["star_caps"] += 1
                    exc = st["E_star"] - E_prev
                    stats["max_excess"] = max(stats["max_excess"], exc / scale)
                    if exc > 1e-5 * scale:
                        stats["star_caps_violate"] += 1
                    if cuts:
                        stats["star_caps_with_cuts"] += 1
                else:
                    stats["star_nocaps"] += 1
                    if st["E_star"] > E_prev + 1e-5 * scale:
                        stats["star_nocaps_rise"] += 1
        prev, prev_e = x, e
print(stats)
if stats["star_caps_violate"]:
    raise SystemExit("Zero-cap-excess implication failed the scaled-tolerance test.")
