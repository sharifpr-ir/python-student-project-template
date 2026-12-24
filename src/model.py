"""1D transient heat conduction in a slab with both ends held at 0 degC.

Replace this file with your own model. Keep the pattern: functions that take
numbers and return arrays, with no file access and no plotting.
"""
import numpy as np


def exact(x, t, length, alpha):
    """Analytical solution for the initial profile sin(pi x / L)."""
    return np.exp(-alpha * (np.pi / length) ** 2 * t) * np.sin(np.pi * x / length)


def solve(n, length, alpha, end_time, dt):
    """Crank-Nicolson solution on n grid points. Returns x and T at end_time."""
    if n < 3:
        raise ValueError("n must be at least 3")
    steps = round(end_time / dt)
    if steps < 1 or not np.isclose(steps * dt, end_time):
        raise ValueError("end_time must be a whole number of time steps")

    x = np.linspace(0.0, length, n)
    temperature = np.sin(np.pi * x / length)
    r = alpha * dt / (2.0 * (x[1] - x[0]) ** 2)

    # Only the inner points are unknown; the two ends stay at zero.
    m = n - 2
    second_diff = -2.0 * np.eye(m) + np.eye(m, k=1) + np.eye(m, k=-1)
    left = np.eye(m) - r * second_diff
    right = np.eye(m) + r * second_diff
    step = np.linalg.solve(left, right)

    inner = temperature[1:-1]
    for _ in range(steps):
        inner = step @ inner

    temperature[1:-1] = inner
    temperature[[0, -1]] = 0.0
    return x, temperature


def grid_study(grid_points, length, alpha, end_time, dt):
    """Maximum error and observed order of accuracy for each grid."""
    rows = []
    for n in grid_points:
        x, temperature = solve(n, length, alpha, end_time, dt)
        error = np.max(np.abs(temperature - exact(x, end_time, length, alpha)))
        spacing = length / (n - 1)
        order = None
        if rows:
            previous = rows[-1]
            order = np.log(previous["max_error"] / error) / np.log(
                previous["spacing_m"] / spacing
            )
        rows.append(
            {"points": n, "spacing_m": spacing, "max_error": error, "order": order}
        )
    return rows
