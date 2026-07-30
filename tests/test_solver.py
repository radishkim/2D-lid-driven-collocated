import numpy as np

from lid_driven import SimulationConfig, run_simulation


def test_small_dct_run_is_finite_and_mass_conserving():
    config = SimulationConfig(
        nx=14, ny=14, dt=0.002, max_timestep=8,
        poisson_solver="dct",
    )
    result = run_simulation(config)
    assert result["u"].shape == (14, 14)
    assert np.all(np.isfinite(result["p"]))
    assert result["divergence_history"][-1] < 1.0e-10


def test_default_grid_projection_does_not_amplify_pressure_feedback():
    """Regression test for mixing the Rhie--Chow and projection responses."""
    config = SimulationConfig(
        max_timestep=12,
        poisson_solver="dct",
    )
    result = run_simulation(config)
    errors = result["error_history"]

    assert np.all(np.isfinite(errors))
    assert errors[10] < errors[2]
    assert result["pressure_response"] == config.dt
    assert result["rhie_chow_response"] < config.dt
