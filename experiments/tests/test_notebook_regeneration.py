"""
Verify that `build_nb01..build_nb04` in `build_and_run_notebooks.py` reproduce
every markdown and code cell of the frozen `notebooks/uncertainty_pr/01-04`
notebooks without losing methodology, formulas, explanations, or limitations.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from pr_uncertainty.build_and_run_notebooks import (
    build_nb01,
    build_nb02,
    build_nb03,
    build_nb04,
)

NB_DIR = PROJECT_ROOT / "notebooks" / "uncertainty_pr"


@pytest.mark.parametrize(
    "fname,builder",
    [
        ("01_prepare_uncertainty_features.ipynb", build_nb01),
        ("02_statistics_and_normalization.ipynb", build_nb02),
        ("03_uncertainty_classification.ipynb", build_nb03),
        ("04_model_evaluation_and_comparison.ipynb", build_nb04),
    ],
)
def test_regenerated_notebook_matches_frozen_sources(fname: str, builder):
    frozen_nb = nbformat.read(NB_DIR / fname, as_version=4)
    built_nb = builder()

    assert len(built_nb.cells) == len(frozen_nb.cells), (
        f"Cell count mismatch in {fname}: built={len(built_nb.cells)} vs frozen={len(frozen_nb.cells)}"
    )

    for idx, (c_built, c_frozen) in enumerate(zip(built_nb.cells, frozen_nb.cells)):
        assert c_built["cell_type"] == c_frozen["cell_type"], (
            f"Cell {idx} type mismatch in {fname}: {c_built['cell_type']} vs {c_frozen['cell_type']}"
        )
        src_built = "".join(c_built["source"]).rstrip("\n")
        src_frozen = "".join(c_frozen["source"]).rstrip("\n")
        assert src_built == src_frozen, f"Cell {idx} source mismatch in {fname}"
