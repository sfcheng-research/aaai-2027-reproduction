# Figure provenance

The camera-ready paper uses four PDF assets for three numbered figures. Generate all four from the shipped results with `python -m src.reproduce figures`. Use `--results /path/to/results-root` for a compatible fresh experiment output tree. Generated PDFs are written to `generated/figures/`. Publication PDFs are provided for comparison. [Reference figures](results_release/figures/)

| Panel | Source data and drawing code | Interpretation |
|---|---|---|
| 1 · `fig_platform_schematic.pdf` | [Fixed market and layout](src/plots/schematic.py) | Six agents and four lanes, with 13 agent–lane edges. Node shapes distinguish agents and lanes, edge widths encode shipment volume |
| 2 · `fig_subsidies_v3.pdf` | [Market measurements](results_release/exp2_v3/results.json) · [Numerical plots](src/plots/numerical.py) | Closing-at-each-step subsidy share. Curves are means and bands are one standard deviation over the ten unconditioned seeds per market |
| 3a · `fig_scalability_shapley.pdf` | [Shapley timings](results_release/exp6_shapley_scaling_v2/results.json) · [Numerical plots](src/plots/numerical.py) | Naive and decomposed Shapley CPU times on the same precomputed values in the plotted comparison |
| 3b · `fig_scalability_separation.pdf` | [Separation timings](results_release/dp_scaling/results.json) · [Numerical plots](src/plots/numerical.py) | One separation query per measured point. Paired exhaustive measurements in Concentrated use shared prebuilt costs. The dotted line is a fitted trend. The hollow Homogeneous point at 40 uses synthetic factor values |

The camera-ready export used Matplotlib 3.10.0 with the Agg backend and `pdf.fonttype = 42`. Both the source assets and regenerated figures have embedded TrueType fonts. PDF encoding, text metrics and antialiasing can differ by font library and build. Table 2 and Appendix F measure full arrival sequences under the definitions in the paper.
