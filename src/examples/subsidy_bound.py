"""Test the subsidy-growth upper bound under the stated slack condition. Arguments: seed and number of games."""
import itertools, random, sys
from math import factorial
from src.core.ffcp_solver import _ffd_count
from src.core.subsidy_solver_v2 import solve_subsidy_lexicographic_v2

CAP = 30


def make_game(rng, n, n_lanes):
    ships, svc = {}, {}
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
    n = len(N)
    phi = {}
    for i in N:
        others = [a for a in N if a != i]
        s = 0.0
        for S in subsets(others):
            w = factorial(len(S)) * factorial(n - len(S) - 1) / factorial(n)
            s += w * (vd[S | {i}] - vd[S])
        phi[i] = s
    return phi


rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
n_inst = int(sys.argv[2]) if len(sys.argv) > 2 else 300
st = dict(arrivals=0, star=0, star_delta_pos=0, star_rise=0,
          bound_violations=0, max_violation=0.0, max_rise_over_delta=0.0,
          star_delta_zero=0, star_delta_zero_rise=0)
for inst in range(n_inst):
    n = rng.randint(3, 6)
    n_lanes = rng.randint(1, 3)
    v = make_game(rng, n, n_lanes)
    order = list(range(n))
    rng.shuffle(order)
    prev = prev_e = None
    for t in range(1, n + 1):
        N = order[:t]
        vd = {S: v(S) for S in subsets(N)}
        phi = shapley(N, vd)
        e, info = solve_subsidy_lexicographic_v2(N, phi, vd, prev, mode="lazy")
        x = {i: phi[i] - e[i] for i in N}
        if t >= 2:
            st["arrivals"] += 1
            inc = order[:t - 1]
            f = order[t - 1]
            Ninc = frozenset(inc)
            mu = lambda A: vd[A | {f}] - vd[A]
            scale = max(1.0, vd[frozenset(N)])
            tol = 1e-6 * scale
            star = all(mu(Ninc) - mu(C) <= (vd[C] - sum(prev[i] for i in C)) + tol
                       for C in subsets(inc))
            if star:
                st["star"] += 1
                E_prev = sum(prev_e.values())
                delta = (sum(max(prev[i] - phi[i], 0.0) for i in inc)
                         + max(mu(Ninc) - phi[f], 0.0))
                rise = info["E_star"] - E_prev
                viol = rise - delta
                st["max_violation"] = max(st["max_violation"], viol / scale)
                if viol > 1e-5 * scale:
                    st["bound_violations"] += 1
                if delta > tol:
                    st["star_delta_pos"] += 1
                    if rise > 1e-5 * scale:
                        st["star_rise"] += 1
                        st["max_rise_over_delta"] = max(st["max_rise_over_delta"], rise / delta)
                else:
                    st["star_delta_zero"] += 1
                    if rise > 1e-5 * scale:
                        st["star_delta_zero_rise"] += 1
        prev, prev_e = x, e
print(st)
if st["bound_violations"] or st["star_delta_zero_rise"]:
    raise SystemExit("Subsidy-growth bound failed the scaled-tolerance test.")
