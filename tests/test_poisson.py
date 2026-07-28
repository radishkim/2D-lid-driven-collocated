import numpy as np
import pytest

from lid_driven.config import SimulationConfig
from lid_driven.poisson import solve_poisson
from lid_driven.poisson.common import apply_laplacian_inner


@pytest.mark.parametrize("name,tolerance", [
    ("dct", 1.0e-10),
    ("sor", 2.0e-7),
    ("multigrid", 2.0e-5),
])
def test_poisson_manufactured_solution(name, tolerance):
    nx = ny = 16
    dx = dy = 1.0 / nx
    x = (np.arange(nx) + 0.5) * dx
    exact = np.cos(2.0 * np.pi * x[:, None]) * np.cos(np.pi * x[None, :])
    rhs = np.zeros((nx + 2, ny + 2))
    rhs[1:-1, 1:-1] = apply_laplacian_inner(exact, dx, dy)
    config = SimulationConfig(
        nx=nx + 2, ny=ny + 2, poisson_solver=name,
        pressure_tolerance=1.0e-8, sor_tolerance=1.0e-8,
        sor_max_iter=30_000, multigrid_max_cycles=300,
    )
    phi = solve_poisson(rhs, dx, dy, config)
    residual = rhs[1:-1, 1:-1] - apply_laplacian_inner(
        phi[1:-1, 1:-1], dx, dy
    )
    assert np.max(np.abs(residual)) < tolerance
