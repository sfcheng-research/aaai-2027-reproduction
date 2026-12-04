# Reproduction guide

Run the commands from the repository root after following [ENVIRONMENTS.md](ENVIRONMENTS.md). The fast path uses the recorded measurements. The fresh-run path invokes the calculators that generated them. All studies use synthetic data defined in [the case manifest](dataset_release/cases.json).

## 1. Verification and paper outputs

~~~bash
python -m src.reproduce environment
python -m src.reproduce verify
python -m src.reproduce figures
python -m src.exact.replay_cost_gaps
~~~

`verify` writes `generated/tables/{table1.tex,table2.tex,appendix_f.tex,per_run_seconds.csv,widths.csv}` and `generated/summary.json`. It reselects the matched seed sets from the raw screened cases, recomputes the means and standard deviations and compares all 45 cells with Table 1. It independently maximizes charge-to-exact-cost ratios on the saved lane tables at every arrival. The separate packing-gap command regenerates the original 260,000 coalition evaluations and checks each instance’s archived mean and maximum. The four figure PDFs are written to `generated/figures/`.

Useful numerical checks:

| Quantity | What to expect |
|---|---:|
| §7.2 capped-Shapley violating steps per 300, Concentrated / Fragmented / Homogeneous | 208 / 64 / 93 |
| Closing subsidy share for large-first / small-first orders | 2.65% / 5.52% |
| Mean and population SD of closing shares over 20 random orders | 3.12% ± 0.93% |
| Largest early-to-late difference in mean cost, as a share of early mean cost | 1.09% |
| Exact-cost certification scope | 20 instances, 600 arrivals, 9,300 singleton checks |
| Worst FFD allocation overcharge / largest closing subsidy-share change | 0.56007% of coalition cost / 0.13634 percentage points |
| Largest original sampled **cost** overestimate at coalition sizes of at least five | 2.03544%, rounded to 2.04% |
| Timings | 40 market + 92 sparse + 9 wide-lane + 30 matched + 22 arrival-order runs |

## 2. Generate the instances

~~~bash
python -m src.instances B_fragmented --n 30 --seed 42
python -m src.instances realistic --n 30 --seed 42 --order random_01
python -m src.widths
~~~

The generated Fragmented case can be compared directly with `dataset_release/fragmented_seed42.json`. Width computation uses only agent–lane membership and therefore avoids materializing the exponential cost tables.

## 3. Core results from fresh experiments

For the allocation LPs/QPs, confirm that the full solver passes the edition test:

~~~bash
python -m src.reproduce environment --solver
export DSFAP_CPLEX_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export EXP2_PARALLEL=0 EXP4_WORKERS=4
python -m src.experiments.exp2_v3 30 10
python -m src.experiments.exp3_v3 30 20 42
~~~

The first command after setting environment variables generates the 30 unconditioned market instances used in Figure 2. The second runs the two role-based and 20 random arrival orders in §7.3. The published baseline screen is a separate experiment:

~~~bash
python -m src.experiments.exp4_v3 30 30 42 A_top_heavy
python -m src.experiments.exp4_v3 30 10 42 B_fragmented
python -m src.experiments.exp4_v3 30 300 42 C_homogeneous
python -m src.experiments.exp4_merge_sweep 30
python -m src.experiments.exp4_select_matched 30 10
python -m src.experiments.verify_table1 generated/exp4_v3_matched/results.json results_release/paper_tables/table1.tex
~~~

The initial Homogeneous screen recorded five failed solves among 300 candidates and 23 observed qualifiers. Unknown outcomes are retained as failures. A fresh solver can resolve a previously failed case. To validate exactly the original 30 selected seeds, use the matched replay in step 5. `EXP4_WORKERS` controls parallel cells, including the memory-intensive Homogeneous ones.

Recompute the caching and Figure 3 component measurements with:

~~~bash
python -m src.experiments.exp1_caching_v2
python -m src.experiments.exp6_shapley_scaling_v2
python -m src.experiments.bench_dp_scaling
python -m src.reproduce figures --results generated
~~~

The final line uses the new `exp2_v3`, `exp6_shapley_scaling_v2` and `dp_scaling` results. Exhaustive separation at 30 agents is a substantial CPU job. The plotted Homogeneous surrogate at 40 is identified in [the figure provenance](FIGURE_PROVENANCE.md).

## 4. Exact packing, allocation certificates and mathematical examples

~~~bash
python -m src.experiments.exp11_ffd_audit
python -m src.exact.exact_game_rerun 5
python -m src.exact.exact_ratio_check 5
python -m src.exact.singleton_slack --tables generated/exact/exact_tables
~~~

The first study measures FFD packing errors. It is exhaustive on all lane subsets for ten Fragmented and three Concentrated instances and samples the three Homogeneous lanes. The second solves paired DSFAP trajectories on exact and FFD costs for ten seeds in each of Concentrated and Fragmented. The third rebuilds the corresponding exact tables and records the worst relative overcharge at every prefix. The positional argument `5` is the process count for those two drivers. The stricter release checks require an optimal solver status for an exact packing solve. The original reference tables and all paired charges remain available for verification without any new optimization.

~~~bash
python -m src.examples.carry_forward
python -m src.examples.subsidy_bound 0 300
python -m src.examples.subsidy_bound 1 300
python -m src.examples.cap_and_cuts 0 300
python -m src.examples.qp_budget
~~~

The carry-forward example produces two entrant-pair LP cuts and a subsidy rise of 1/6 at the third arrival. Its total cap excess is 1/3. For Appendix E, the last command obtains a total of 1 under the two-stage rule and 4/3 under the QP-only rule.

## 5. Table 2 and Appendix F from the reference timing protocols

The archived values can be regenerated with `python -m src.reproduce timings`. For fresh measurements on suitable hardware, use:

~~~bash
python -m src.timing.run_study market --workers 10
python -m src.timing.run_study sparse --workers 8
python -m src.timing.run_study wide
python -m src.timing.run_study replay --workers 16
python -m src.reproduce timings --input generated/timing
~~~

The launcher uses the released seeds and order matrix, sets single-thread solver/BLAS limits, and reuses completed cases. The market and sparse drivers load the earlier cache and elimination implementations in `src/timing/reference/`. The wide-lane and matched/order replay drivers use `src/core/`. This preserves the implementation distinction between the original market/sparse timing series and the later wide-lane study. The replay checks matching original inputs and outcome tolerances before its records are eligible for a table.

The wide launcher shares each instance’s build across orders. By default it uses up to 96 or 100 workers, according to the reference configuration and available logical CPUs. `--build-workers` overrides this count. Keep its `tables/` directory until all associated orders finish. A small run exercises the same path on a laptop:

~~~bash
python -m src.timing.wide build sparse_n12_L6_s42 --out generated/small-wide --workers 2
python -m src.timing.wide run sparse_n12_L6_s42 index --out generated/small-wide
python -m src.timing.replay --smoke --out generated/smoke
~~~

For the direct replay command, export the thread caps shown in step 3. The smoke run uses one of the actual matched Fragmented instances and one of the saved arrival orders.

### Interpreting the timers

- The headline wall time includes table construction and processing every arrival. Independent certification is reported separately. The market audit also tests the capped-Shapley rule.
- Market and matched timings charge lane-factor preparation and min-fill ordering to the table column. The other families time factor preparation inside separation. Time spent filling a lazy entry within a Shapley query remains in the Shapley column.
- Wide-lane CPU totals include worker CPU for the build and process CPU for the single-core mechanism. Independent checks and disk reload time are excluded from the headline total. Several rows may share a build, so summing those rows counts it repeatedly.
- The six sparse runs at 1,280 forwarders averaged 32.84 minutes. The single random-order, 300-forwarder run at lane size 28 took 7.96 wall-hours for construction and 11.35 hours for the mechanism. Construction consumed 777.54 worker CPU-hours. These are measured runtimes, not deterministic test targets.
