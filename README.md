# Keeping the Core — reproduction package

This package reproduces the experiments in *Keeping the Core: Dynamic Fair and Stable Cost Sharing for Freight Forwarding* by Shih-Fen Cheng and Pang-Jin Tan (AAAI-27). It includes the synthetic market generators, the two-stage allocation mechanism, the original measured results, and the scripts for both the conference paper and the extended technical appendix.

## Start here

From the root of a clean checkout, install the locked Python 3.12 environment and run:

~~~bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python --require-hashes requirements.lock
source .venv/bin/activate
python -m src.reproduce verify
python -m src.reproduce figures
~~~

The verification reconstructs the 45 baseline comparison cells from the screened instances, the five headline timing rows and all 193 timing rows in Appendix F. It recalculates the 14 network widths and checks the saved allocations against exact costs at 600 arrivals. Files written by these commands appear in `generated/`. These two commands run without IBM CPLEX. Solving for new allocations requires a working CPLEX Python installation. [Reproduction guide](REPRODUCE.md) · [Environment and solver setup](ENVIRONMENTS.md)

## Layout

| Path | Contents |
|---|---|
| [dataset_release/](dataset_release/) | Seed and order manifest, instance definitions and a complete example market |
| [results_release/](results_release/) | Synthetic study outputs, reference tables and figures, exact lane tables, timing records and checksums |
| [src/](src/) | Cost and allocation solvers, generators, experiments, certification, table and figure writers |
| [MANIFEST.md](MANIFEST.md) | Paper result → input → producing program → release output |
| [FIGURE_PROVENANCE.md](FIGURE_PROVENANCE.md) | Exact data and plotting functions for the four assets in Figures 1–3 |
| [CODE_EXCLUSIONS.md](CODE_EXCLUSIONS.md) | Release scope, compiler/solver dependencies and omitted intermediate data |

## What the figures and numbers mean

Table 1 uses ten **matched** final-core-nonempty cases in each market. The market study and capped-Shapley results use seeds 42–51 **without that condition**. The worst relative coalition overcharge of the FFD allocations in the two certified markets is 0.56007%. The 2.04% figure is the largest sampled **packing-cost** overestimate among coalitions with at least five members. Runtime tables report measurements on the reference machine. New clocks will vary with hardware, solver and worker count. [Tables and certificates](REPRODUCE.md) · [Reference records](results_release/README.md)

## Citation and license

Shih-Fen Cheng and Pang-Jin Tan. 2026. *Keeping the Core: Reproduction Package*. The accompanying paper is *Keeping the Core: Dynamic Fair and Stable Cost Sharing for Freight Forwarding*, AAAI-27. The authors’ code is released under the MIT license. [Repository address](https://github.com/sfcheng-research/aaai-2027-reproduction) · [Citation metadata](CITATION.cff) · [MIT license](LICENSE)
