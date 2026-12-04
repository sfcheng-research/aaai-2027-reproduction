# Environments and requirements

Use a 64-bit Python 3.12 installation. The release lock covers the open-source dependencies. Original experiments ran on Linux, and the release was also tested on macOS arm64. Commands below run from the package root.

## Open-source environment

~~~bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python --require-hashes requirements.lock
source .venv/bin/activate
python -m src.reproduce environment
~~~

With an existing Python 3.12 installation, `python -m venv .venv` followed by `.venv/bin/python -m pip install --require-hashes -r requirements.lock` is equivalent. `requirements.in` records the direct dependencies and `requirements.lock` records the resolved versions and package hashes. NumPy implements the lane factors, NetworkX and Matplotlib produce the diagrams, and PuLP supplies the arc-flow packing interface. The plotting code uses the headless Agg backend and embeds TrueType fonts in the PDFs.

The original figure renderer on macOS arm64 used Python 3.12.2, Matplotlib 3.10.0, FreeType 2.12.1, NumPy 1.26.4, NetworkX 3.4.2, SciPy 1.17.1 and fontTools 4.55.3. The distributed plot functions regenerate all four reference images pixel-for-pixel at 144 dpi in that environment. The locked PyPI environment also generates all four and was used for the independent numerical checks.

## Solver for new allocations

Install a compatible, appropriately licensed IBM ILOG CPLEX Python API in the active environment, or set `CPLEX_PYTHON_PATH` to the directory containing the installed `cplex` package. An importable API is tried first. Run this test before an optimization sweep:

~~~bash
python -m src.reproduce environment --solver
~~~

The probe solves a 1,500-variable problem. The Community Edition size limit can block the larger LPs or QPs even when the API imports successfully. CPLEX supplies DSFAP and the optimization baselines. The exact arc-flow bin-count subproblem uses PuLP with CPLEX (command line or Python) or CBC when available. The public exact-audit paths stop on an uncertified solver status. Cached allocation certificates, width calculations, table and figure reconstruction, and the Shapley/separation component benchmarks need no CPLEX license.

## Timing protocol

The reference machine was an Intel Xeon Gold 6154 system with 144 logical CPUs and 512 GB nominal RAM. The latest 52 replays used full CPLEX 22.2.0.0, Python 3.12.13 and NumPy 2.4.6. Each mechanism trajectory used one solver thread. The wide-lane builds used 96 or 100 worker processes. The public lock provides a portable environment. Compiler and library differences can change elapsed times and the last digits of floating-point solutions.

~~~bash
export DSFAP_CPLEX_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
~~~

The family launcher sets these caps automatically. For commands under `src.experiments`, `EXP4_WORKERS` limits independent baseline cells and `EXP2_PARALLEL=0` serializes the unconditioned market experiments. `FREIGHT_OUTPUT` overrides the default output root, `generated/`. Heavy table builds also need sufficient disk and RAM. At 300 forwarders with lane size 28, the original build stored about 40 GiB of lane tables and the mechanism used roughly 131 GiB peak memory. [Full run matrix](REPRODUCE.md)
