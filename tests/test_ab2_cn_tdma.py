import numpy as np

from lid_driven import SimulationConfig
from lid_driven.grid import initialize_fields
from lid_driven.linalg import tdma
from lid_driven.operators import (
    momentum_pressure_response,
    solve_u_diffusion_tdma,
)


def test_default_grid_is_130_square_including_ghost_cells():
    config = SimulationConfig()
    fields = initialize_fields(config)

    assert config.nx == config.ny == 130
    assert config.physical_nx == config.physical_ny == 128
    assert fields["u"].shape == (130, 130)
    assert fields["p"].shape == (130, 130)
    assert fields["u_face"].shape == (129, 130)
    assert fields["v_face"].shape == (130, 129)
    assert config.poisson_solver == "sor"
    assert config.sor_omega == 1.7


def test_ghost_ended_tdma_matches_dense_interior_system():
    # Indices 0 and -1 are ghost ends; indices 1:5 are four unknowns.
    n = 6
    lower = np.full(n, -1.0)
    diagonal = np.full(n, 4.0)
    upper = np.full(n, -1.0)
    rhs = np.zeros(n)
    rhs[1:-1] = np.array([1.0, 2.0, 3.0, 4.0])

    interior_matrix = np.diag(np.full(4, 4.0))
    interior_matrix += np.diag(np.full(3, -1.0), -1)
    interior_matrix += np.diag(np.full(3, -1.0), 1)
    expected = np.linalg.solve(interior_matrix, rhs[1:-1])

    solution = tdma(lower, diagonal, upper, rhs)
    assert np.allclose(solution[1:-1], expected)
    assert solution[0] == solution[-1] == 0.0


def test_zero_momentum_rhs_gives_zero_tdma_correction():
    config = SimulationConfig(nx=10, ny=10, max_timestep=1)
    rhs = np.zeros((config.nx, config.ny))
    correction = solve_u_diffusion_tdma(
        rhs, config.dx, config.dy, config.dt, config.re
    )

    assert np.all(correction == 0.0)
    assert momentum_pressure_response(
        config.dx, config.dy, config.dt, config.re
    ) > 0.0
