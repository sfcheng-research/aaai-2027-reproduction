"""Numerical paper panels; inputs may be archived measurements or a regenerated dataset."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.paths import RESULTS, OUTPUT

DATA_DIR = RESULTS
plt.rcParams.update({
    'font.size': 9,
    'font.family': 'serif',
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'legend.fontsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 150,
    'lines.linewidth': 1.5,
    'lines.markersize': 4,
})



def save_figure(fig, filename):
    out = OUTPUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / filename, bbox_inches="tight", metadata={"CreationDate": None})

plt.rcParams["pdf.fonttype"] = 42

def fig_scalability_shapley():
    with open(os.path.join(DATA_DIR, "exp6_shapley_scaling_v2",
                           "results.json")) as f:
        sh = json.load(f)

    nvd = sh["naive_vs_decomposed"]
    RED, BLUE = '#b2182b', '#2166ac'

    fig, ax1 = plt.subplots(1, 1, figsize=(3.4, 2.6))

    # naive global 2^n vs per-lane decomposition
    n_nvd = [r["n"] for r in nvd]
    ax1.semilogy(n_nvd, [r["naive_s"] for r in nvd], 's-', color=RED,
                 label='Naive ($2^n$)', markersize=3)
    ax1.semilogy(n_nvd, [r["decomp_s"] for r in nvd], 'o-', color=BLUE,
                 label='Decomposed', markersize=3)
    ax1.set_xlabel('Number of agents $n$')
    ax1.set_ylabel('Shapley CPU time (s)')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3, which='both')

    fig.tight_layout()
    save_figure(fig, "fig_scalability_shapley.pdf")
    plt.close(fig)


def fig_scalability_separation():
    with open(os.path.join(DATA_DIR, "dp_scaling", "results.json")) as f:
        dp = json.load(f)

    RED, BLUE, GREEN, ORANGE = '#b2182b', '#2166ac', '#4dac26', '#E69F00'

    fig, ax2 = plt.subplots(1, 1, figsize=(3.4, 2.6))

    # separation: lane-factor DP (2^tw) vs exhaustive 2^n, measured to n=30
    structs = dp["structures"]
    scan = sorted((r["n"], r["cpu_s"]) for r in dp["scan"])
    ns_sc = [x for x, _ in scan]
    t_sc = [y for _, y in scan]
    studied = max(ns_sc)
    sty = {"Concentrated": (BLUE, "s"), "Fragmented": (GREEN, "D"),
           "Homogeneous": (ORANGE, "^")}
    max_n = max(r["n"] for recs in structs.values() for r in recs)
    coef = np.polyfit(ns_sc, [math.log2(t) for t in t_sc], 1)
    nn = np.linspace(min(ns_sc), max_n, 60)
    ax2.semilogy(nn, [2 ** (coef[0] * x + coef[1]) for x in nn], ':',
                 color=RED, lw=1.0)
    ax2.semilogy(ns_sc, t_sc, 'o-', color=RED, markersize=3,
                 label='Exhaustive $2^n$')
    for name, recs in structs.items():
        c, m = sty.get(name, ('C4', 'v'))
        ax2.semilogy([r["n"] for r in recs], [r["dp_s"] for r in recs],
                     m + '-', color=c, markersize=3, label=f'DP: {name}')
        # separation-only points (timed over a placeholder cost oracle because
        # the exact 2^L build is infeasible): draw hollow to flag provenance
        ph = [(r["n"], r["dp_s"]) for r in recs
              if r.get("oracle") == "placeholder"]
        if ph:
            ax2.semilogy([x for x, _ in ph], [y for _, y in ph], m, color=c,
                         markersize=5, markerfacecolor='white',
                         markeredgewidth=0.9, zorder=5)
    ax2.axvline(studied, color='0.55', ls='--', lw=0.7, zorder=0)
    ax2.text(studied - 0.5, ax2.get_ylim()[1], 'studied $n$', rotation=90,
             va='top', ha='right', fontsize=6, color='0.4')
    ax2.set_xlabel('Number of agents $n$')
    ax2.set_ylabel('Separation CPU time (s)')
    ax2.legend(loc='upper left', fontsize=6.5)
    ax2.grid(True, alpha=0.3, which='both')

    fig.tight_layout()
    save_figure(fig, "fig_scalability_separation.pdf")
    plt.close(fig)


def fig_subsidies_v3():
    """n=30 market-structure subsidy trajectories (exp2_v3, 15/15/3 lanes).

    Same three structures as fig_subsidies but at n=30 and read from the
    decomposed-Shapley v3 driver; written to a v3-specific file so main_v2's
    n=20 figure is untouched."""
    with open(os.path.join(DATA_DIR, "exp2_v3", "results.json")) as f:
        data = json.load(f)

    n = data["n_forwarders"]
    aggregates = data["aggregates"]
    colors = {
        "A_top_heavy": '#2166ac',
        "B_fragmented": '#4dac26',
        "C_homogeneous": '#b2182b',
    }

    fig, ax = plt.subplots(1, 1, figsize=(4.5, 2.8))

    ymax = 0.0
    for name in ["A_top_heavy", "B_fragmented", "C_homogeneous"]:
        a = aggregates[name]
        mean = np.array(a["subsidy_pct_trajectory_mean"])
        sd = np.array(a["subsidy_pct_trajectory_std"])
        t = np.arange(1, len(mean) + 1)
        ax.plot(t, mean, 'o-', label=a["label"], color=colors[name], markersize=3)
        ax.fill_between(t, mean - sd, mean + sd, color=colors[name], alpha=0.2)
        ymax = max(ymax, float((mean + sd).max()))

    ax.set_xlabel('Step $t$ (number of agents)')
    ax.set_ylabel('Total subsidy (% of $v(N_t)$)')
    ax.legend(loc='upper left', fontsize=7)
    ax.set_xticks([1, 10, 20, 30][:max(1, n // 10 + 1)])
    ax.set_ylim(-0.2, ymax * 1.15 + 0.2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    save_figure(fig, "fig_subsidies_v3.pdf")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(RESULTS))
    DATA_DIR = parser.parse_args().results
    fig_subsidies_v3()
    fig_scalability_shapley()
    fig_scalability_separation()
