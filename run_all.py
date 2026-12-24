"""Run the whole project: python run_all.py"""
import csv
import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.model import exact, grid_study, solve

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    RESULTS.mkdir(exist_ok=True)
    length = config["length_m"]
    alpha = config["diffusivity_m2_s"]
    end_time = config["end_time_s"]
    dt = config["time_step_s"]

    rows = grid_study(config["grid_points"], length, alpha, end_time, dt)
    with open(RESULTS / "grid_study.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    coarse = min(config["grid_points"])
    x, temperature = solve(coarse, length, alpha, end_time, dt)
    x_fine = np.linspace(0.0, length, 200)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    left.plot(x_fine, exact(x_fine, end_time, length, alpha), label="Analytical")
    left.plot(x, temperature, "o", label=f"Numerical, {coarse} points")
    left.set(xlabel="x (m)", ylabel="T (°C)", title=f"Temperature at t = {end_time:g} s")
    left.legend()
    right.loglog([r["spacing_m"] for r in rows], [r["max_error"] for r in rows], "o-")
    right.set(xlabel="Grid spacing (m)", ylabel="Maximum error (°C)", title="Grid study")
    for axis in (left, right):
        axis.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(RESULTS / "validation.png", dpi=150)
    plt.close(fig)

    versions = (
        f"Python {platform.python_version()}\n"
        f"numpy {np.__version__}\n"
        f"matplotlib {matplotlib.__version__}\n"
    )
    (RESULTS / "versions.txt").write_text(versions, encoding="utf-8")

    for row in rows:
        order = "" if row["order"] is None else f"  order = {row['order']:.2f}"
        print(f"{row['points']:4d} points  max error = {row['max_error']:.3e}{order}")


if __name__ == "__main__":
    main()
