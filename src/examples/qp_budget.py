"""Appendix E's fixed-budget comparison, solved using the two actual solver modes."""

import math

from src.core.subsidy_solver_v2 import solve_subsidy_lexicographic_v2


def main():
    agents = [1, 2, 3]
    cost = {frozenset(): 0, **{frozenset([i]): 4 for i in agents}}
    cost.update(
        {
            frozenset([1, 2]): 4,
            frozenset([1, 3]): 4,
            frozenset([2, 3]): 6,
            frozenset(agents): 8,
        }
    )
    phi = {1: 2.0, 2: 3.0, 3: 3.0}
    for two_stage, target in [(True, 1.0), (False, 4 / 3)]:
        subsidies, _ = solve_subsidy_lexicographic_v2(
            agents, phi, cost, mode="full", two_stage=two_stage
        )
        obtained = sum(subsidies.values())
        if not math.isclose(obtained, target, abs_tol=1e-5):
            raise ValueError(f"Expected {target}, observed {obtained}")
        print(
            f"{'Two-stage' if two_stage else 'QP only'}: total {obtained:.6f}; {subsidies}"
        )


if __name__ == "__main__":
    main()
