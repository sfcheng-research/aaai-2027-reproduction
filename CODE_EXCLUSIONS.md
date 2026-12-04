# Release scope

The repository contains the numerical work reported in the main paper and technical appendix. It includes the live solver, the earlier cache and separation implementations used for the original X1/E1 component accounting, the generators, the figure and table writers, and the recorded synthetic inputs and outputs. [Artifact manifest](MANIFEST.md)

| Excluded material | Reason |
|---|---|
| Commercial solver binaries, installations and license files | Obtain a compatible CPLEX installation independently if you need fresh optimization runs |
| Carrier contract rates, bookings and individual records | All study inputs are synthetic. The seed and order manifest fully specifies the generated inputs |
| Large precalculated wide-lane arrays | Rebuild from the instance generator. The 300-agent wide instance alone required about 40 GiB of saved tables. Measured build totals and every reported run are included |
| Editorial correspondence, submission forms, manuscript history, earlier drafts and unrelated experiments | The release supplies the paper-facing numerical artifacts. The reference table snippets and figures are sufficient for comparison |
| Superseded scientific claims and pilots outside the final paper | The withdrawn 528× comparison, optional departures pilot and small-instance I4EA pilot are outside the reported final experiments |
| Machine-specific command histories, account paths and desktop metadata | Reference results retain case identities, failure reasons, algorithm settings and numeric observations |

A fresh run writes to `generated/`. The release checksums cover `dataset_release/` and `results_release/` so that new computations can be compared with the original observations. The [MIT license](LICENSE) covers the authors’ code. Third-party libraries and the external solver keep their own licenses.
