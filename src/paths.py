"""Portable roots for immutable reference results and newly generated output."""

import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_release"
OUTPUT = (
    Path(os.environ.get("FREIGHT_OUTPUT", ROOT / "generated")).expanduser().resolve()
)


def finite_json(value):
    """Represent unavailable numeric outcomes (e.g. no proper singleton prefix) as null."""
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
