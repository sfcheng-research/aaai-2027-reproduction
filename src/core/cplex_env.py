"""Locate and import the CPLEX Python API.

Some CPLEX releases ship the bindings as a pip wheel (``import cplex`` just
works); others expose them only as a directory that must be added to
``sys.path``. Set that directory via the ``CPLEX_PYTHON_PATH`` env var::

    export CPLEX_PYTHON_PATH=/path/to/CPLEX_Studio/cplex/python/<ver>/<platform>
"""

import os
import sys

# Only used for directory-based installs; ignored when ``cplex`` imports.
CPLEX_PATH = os.environ.get("CPLEX_PYTHON_PATH", "")


def import_cplex():
    """Import and return the ``cplex`` module.

    Tries the importable module first, then ``CPLEX_PATH``.
    """
    try:
        import cplex
        return cplex
    except ImportError:
        if CPLEX_PATH and CPLEX_PATH not in sys.path:
            sys.path.insert(0, CPLEX_PATH)
        import cplex
        return cplex


def has_cplex():
    """True if the CPLEX Python API can be imported."""
    try:
        import_cplex()
        return True
    except Exception:
        return False
