# Reference results

These are the recorded numeric inputs for regenerating the printed tables, statistics and figures. Fresh computations write to `generated/` by default. [Checksums for all released data and reference outputs](SHA256SUMS) · [Artifact manifest](../MANIFEST.md)

| Directory | Unit of observation |
|---|---|
| `exp1_caching_v2/` | Caching versus from-scratch timing over five 20-forwarder instances |
| `exp2_v3/` | Unconditioned market study, each seed and arrival |
| `exp3_v3/` | The 22 saved trajectories with each agent’s final and intermediate charges |
| `exp4_v3/` and `exp4_v3_matched/` | The screened sweep with failure records, and the selected five-rule comparison |
| `exp6_shapley_scaling_v2/` and `dp_scaling/` | Individual computations behind Figure 3 |
| `exp11_ffd_audit/` | Lane-packing and coalition-cost audit, including its positive controls |
| `exact/` | Paired FFD/exact outcomes and relative certificates. Each of the 20 `exact_tables/*.npz` files contains a complete exact cost vector for each lane. The corresponding JSON gives its bit-mask membership order and the trajectories |
| `timing/market/` and `timing/sparse/` | 40 market trajectories and 92 bounded-lane trajectories |
| `timing/wide/build/` and `timing/wide/runs/` | Five shared parallel builds and nine single-core arrival orders |
| `timing/replay/` | The 30 matched and 22 arrival-order timing replays with their outcome differences |
| `paper_tables/` and `figures/` | Clean typeset reference tables and the four publication figure PDFs |

A CPU-second counts process work. A wall-second counts elapsed time. Reported wide-lane build CPU is summed across workers. Shares use each game's own final grand-coalition cost. In the older exact audit, unavailable measurements are null. The later release also uses JSON null for undefined proper-coalition extrema at the single-agent step. Where a reference record omits run-machine identifiers or command-line paths, its numerical fields are preserved. [Timing definitions and replay procedures](../REPRODUCE.md)
