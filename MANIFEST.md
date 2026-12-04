# Paper-to-code manifest

| Paper artifact | Producing code | Released evidence and reproduction |
|---|---|---|
| Figure 1, forwarder–lane diagram | [Schematic](src/plots/schematic.py) | Six agents, four lanes, fixed example. `python -m src.reproduce figures` |
| §6 and App. A, incremental Shapley caching | [Caching experiment](src/experiments/exp1_caching_v2.py) | [Five-seed timings](results_release/exp1_caching_v2/results.json), mean speedup 1.58× |
| Table B.1 and §§6–7, lane occupancy and width | [Geometry-only verifier](src/widths.py) · [Elimination order](src/core/separation_dp.py) | [All 14 printed rows](results_release/paper_tables/widths.tex). `python -m src.widths` |
| Figure 2 and §7.1, subsidies, savings and funding ratios | [Market experiment](src/experiments/exp2_v3.py) · [Statistics](src/summaries.py) | [Market trajectories](results_release/exp2_v3/results.json), seeds 42–51 each |
| Table 1, five mechanisms on matched seeds | [Baseline solver](src/experiments/exp4_v3.py) · [Selection and aggregation](src/experiments/exp4_select_matched.py) | [Screened sweep](results_release/exp4_v3/) · [Selected results](results_release/exp4_v3_matched/) · [45 printed cells](results_release/paper_tables/table1.tex) |
| §7.2, capped-Shapley baseline | [Market timing and post-solve audit](src/timing/market.py) | [Per-arrival flags](results_release/timing/market/), 208/300, 64/300 and 93/300 violating arrivals on the unconditioned markets |
| §7.3, ordering risk and early/late comparison | [Arrival-order experiment](src/experiments/exp3_v3.py) · [Per-agent statistics](src/summaries.py) | [Original permutations and charges](results_release/exp3_v3/results.json). The early/late statistic compares mean charges in the first and last thirds of arrival positions |
| Figure 3a, Shapley component times | [Benchmark](src/experiments/exp6_shapley_scaling_v2.py) | [Component timings](results_release/exp6_shapley_scaling_v2/results.json) |
| Figure 3b, separation component times | [Benchmark](src/experiments/bench_dp_scaling.py) | [Scans, elimination and surrogate marker](results_release/dp_scaling/results.json) |
| Table 2 and Appendix F, per-stage timings | [Market](src/timing/market.py) · [Sparse](src/timing/sparse.py) · [Wide](src/timing/wide.py) · [Matched and order replays](src/timing/replay.py) | [Five timing series](results_release/timing/) · [Stage reduction](src/timing/tables.py). 25 headline cells and 1,351 detailed cells over 193 runs |
| Appendix C, subsidy-growth bound | [18/18/12 worked example](src/examples/carry_forward.py) · [Bound check](src/examples/subsidy_bound.py) · [Zero-excess cut check](src/examples/cap_and_cuts.py) | Executable small games. The worked example has cap excess 1/3 and actual subsidy growth 1/6 |
| Appendix D, packing approximation | [Initial audit](src/experiments/exp11_ffd_audit.py) · [Size-specific replay](src/exact/replay_cost_gaps.py) | [Packing records](results_release/exp11_ffd_audit/) · [Exact lane tables](results_release/exact/exact_tables/). 260,000 coalition evaluations in the exhaustive-lane cells |
| Appendix D, allocation certification and closing subsidies | [Paired solver](src/exact/exact_game_rerun.py) · [Ratio oracle](src/exact/exact_ratio_check.py) · [Independent trajectory check](src/exact/verify_certificates.py) | [Recorded certificates](results_release/exact/). 600 arrivals, 9,300 exact standalone comparisons, maximum overcharge 0.56007%, maximum closing-share change 0.13634 percentage points |
| Appendix E, keeping the optimal subsidy budget | [Actual two solver modes](src/examples/qp_budget.py) | The same one-step cost game gives total subsidies of 1 and 4/3 |

The sample and timing conventions, installation and run commands are in the [reproduction guide](REPRODUCE.md). A timestamp, measured runtime or private-machine path is never an input to the instance generator.
