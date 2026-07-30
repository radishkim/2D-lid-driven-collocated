"""Command-line entry point for the collocated lid-driven cavity solver.

Usage examples:
  python scripts/run_cfd.py
  python scripts/run_cfd.py dct --re 100 --nx 130 --ny 130
"""

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lid_driven import SimulationConfig, run_simulation  # noqa: E402
from lid_driven.grid import cell_coordinates  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Collocated lid-driven cavity")
    parser.add_argument(
        "solver",
        choices=("sor", "dct", "multigrid"),
        nargs="?",
        default="sor",
        help="pressure-correction solver (default: sor, omega=1.7)",
    )
    parser.add_argument("--re", type=float, default=100.0,
                        help="Reynolds number for the simulation")
    parser.add_argument("--nx", type=int, default=130,
                        help="total x size including ghosts")
    parser.add_argument("--ny", type=int, default=130,
                        help="total y size including ghosts")
    parser.add_argument("--dt", type=float, default=0.005,
                        help="time-step size")
    parser.add_argument("--max-steps", type=int, default=1_000_000,
                        help="maximum number of time steps")
    return parser.parse_args()


def main():
    args = parse_args()

    # Build simulation configuration from command-line arguments.
    config = SimulationConfig(
        nx=args.nx, ny=args.ny, re=args.re, dt=args.dt,
        max_timestep=args.max_steps, poisson_solver=args.solver,
    )

    # Save the output under a name that records the solver and Reynolds number.
    output = PROJECT_ROOT / "results" / "data" / (
        f"solution_Re{args.re:g}_{args.nx}x{args.ny}_{args.solver}.npz"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    def save(result):
        x, y = cell_coordinates(config)
        np.savez_compressed(output, **result, x=x, y=y, re=config.re,
                            dx=config.dx, dy=config.dy, dt=config.dt,
                            poisson_solver=config.poisson_solver)

    # Run the simulation and save both checkpointed and final results.

    result = run_simulation(config, checkpoint_callback=save)
    save(result)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
