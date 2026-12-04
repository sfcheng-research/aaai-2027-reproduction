"""The three-agent 18/18/12 carry-forward example from Appendix C."""
import itertools
from fractions import Fraction as F
from src.core.ffcp_solver import _ffd_count
from src.core.subsidy_solver_v2 import solve_subsidy_lexicographic_v2

vol = {1: 18, 2: 18, 3: 12}
def v(S):
    return F(_ffd_count([vol[i] for i in S], 30)) if S else F(0)

def shapley(N):
    N = list(N); n = len(N); phi = {}
    for i in N:
        tot = F(0)
        for perm in itertools.permutations(N):
            k = perm.index(i); pre = frozenset(perm[:k])
            tot += v(pre | {i}) - v(pre)
        phi[i] = tot / len(list(itertools.permutations(N)))
    return phi

def subsets(N):
    N = list(N)
    for r in range(len(N) + 1):
        for c in itertools.combinations(N, r):
            yield frozenset(c)

order = [1, 2, 3]
prev = None
for t in range(1, 4):
    N = order[:t]
    phi = shapley(N)
    vd = {S: float(v(S)) for S in subsets(N)}
    trace = []
    e, st = solve_subsidy_lexicographic_v2(N, {i: float(phi[i]) for i in N}, vd,
                                           prev, mode="lazy",
                                           trace=trace.append)
    x = {i: float(phi[i]) - e[i] for i in N}
    cuts = [(r["stage"], [c for _, c in r["violated"]]) for r in trace if r.get("event") == "separate" and r["violated"]]
    print(f"t={t} N={N} phi={ {i: str(phi[i]) for i in N} } e={ {i: round(e[i],6) for i in N} } "
          f"x={ {i: round(x[i],6) for i in N} } E*={st['E_star']:.6f} cuts={cuts} "
          f"lp_rounds={st['n_cg_iterations_lp']} qp_rounds={st['n_cg_iterations_qp']}")
    if t == 3:
        inc = order[:2]; f = order[2]
        mu = lambda A: v(A | {f}) - v(A)
        sigma = lambda C: v(C) - sum(F(prev[i]).limit_denominator(10**6) for i in C)
        cond = all(mu(frozenset(inc)) - mu(C) <= sigma(C) for C in subsets(inc))
        y = {i: F(prev[i]).limit_denominator(10**6) for i in inc}; y[f] = mu(frozenset(inc))
        stable_y = all(sum(y[i] for i in C) <= v(C) for C in subsets(N))
        caps = {i: (str(y[i]), str(phi[i]), y[i] <= phi[i]) for i in N}
        print("  Thm1 slack condition holds:", cond, "| carry-forward y =", {i: str(y[i]) for i in N},
              "stable:", stable_y, "| cap check (y_i, phi_i, y_i<=phi_i):", caps)
    prev = x
