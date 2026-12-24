import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import exact, grid_study, solve

CASE = dict(length=1.0, alpha=1e-4, end_time=600.0, dt=1.0)


def test_matches_analytical_solution():
    x, temperature = solve(41, **CASE)
    reference = exact(x, CASE["end_time"], CASE["length"], CASE["alpha"])
    assert np.max(np.abs(temperature - reference)) < 1e-3


def test_error_falls_with_second_order():
    rows = grid_study([11, 21, 41], **CASE)
    assert all(1.9 < row["order"] < 2.1 for row in rows[1:])


def test_boundaries_stay_at_zero():
    _, temperature = solve(21, **CASE)
    assert temperature[0] == 0.0 and temperature[-1] == 0.0


def test_bad_time_step_is_rejected():
    with pytest.raises(ValueError):
        solve(21, length=1.0, alpha=1e-4, end_time=10.0, dt=3.0)
