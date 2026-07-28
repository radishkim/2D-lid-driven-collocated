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
