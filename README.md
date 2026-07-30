# 2D Lid-Driven Cavity — Collocated Grid Solver

This repository contains a collocated-grid implementation of the 2D lid-driven cavity solver. It follows the same time-stepping structure as the sibling staggered solver while adding the collocated-specific Rhie–Chow face interpolation and face flux projection required to avoid pressure-velocity decoupling.

## Quick Start

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python scripts/run_cfd.py sor --re 100 --nx 130 --ny 130 --dt 0.005
python scripts/plot_results.py results/data/solution_Re100_130x130_sor.npz
```

If you use PowerShell on Windows, set `PYTHONPATH` as above. On Linux/macOS, use:

```bash
export PYTHONPATH=src
```

## Main execution commands

- Run the simulation with SOR pressure solver:

```bash
python scripts/run_cfd.py sor --re 100 --nx 130 --ny 130 --dt 0.005
```

- Run the simulation with DCT pressure solver:

```bash
python scripts/run_cfd.py dct --re 100 --nx 130 --ny 130 --dt 0.005
```

- Plot an existing result file:

```bash
python scripts/plot_results.py results/data/solution_Re100_130x130_dct.npz
```

- Run unit tests:

```bash
python -m pytest -q
```

## What this solver implements

The collocated solver uses:

- AB2 convection for time advancement of the velocity field
- correction-form Crank–Nicolson diffusion using two TDMA sweeps
- Rhie–Chow face interpolation to reconstruct face-normal velocities from cell-centered velocities and pressure
- pressure projection using a pressure-correction Poisson equation
- face flux correction so that the projected velocity obeys continuity

The time-stepping sequence in `src/lid_driven/solver.py` is:

1. Load simulation parameters
2. Initialize fields and ghost layers
3. Apply boundary conditions
4. For each timestep:
   - compute u/v momentum RHS with AB2 convection, CN diffusion, and old pressure gradient
   - solve the implicit diffusion correction by ADI TDMA
   - build intermediate velocities `uhat`, `vhat`
   - reconstruct predicted face fluxes with Rhie–Chow
   - build the pressure-correction Poisson RHS from face divergence
   - solve for pressure correction `phi`
   - project cell velocities and face fluxes with `phi`
   - update previous and current fields
   - increment physical pressure `p`
   - check convergence and face divergence

## Key methods and files

- `src/lid_driven/config.py`
  - defines `SimulationConfig`
  - includes grid size, Reynolds number, timestep, solver choice, tolerances, and SOR/multigrid parameters

- `src/lid_driven/grid.py`
  - allocates cell-centered fields: `u`, `v`, `up`, `vp`, `p`, `phi`
  - allocates face flux arrays: `u_face`, `v_face`
  - exposes `cell_coordinates()` for plotting

- `src/lid_driven/boundary.py`
  - applies velocity ghost boundary conditions
  - applies pressure Neumann boundary conditions
  - applies closed-wall face flux boundary conditions

- `src/lid_driven/diagnostics.py`
  - computes face divergence
  - computes velocity error between time steps
  - computes maximum absolute velocity

- `src/lid_driven/linalg.py`
  - implements Thomas TDMA solver for one-dimensional tridiagonal systems

- `src/lid_driven/operators.py`
  - builds AB2 momentum RHS with shared convection and pressure gradients
  - solves implicit diffusion correction with split TDMA
  - performs Rhie–Chow interpolation for face fluxes
  - projects both cell velocities and face fluxes with pressure correction
  - updates pressure and removes the arbitrary mean for Neumann well-posedness

- `src/lid_driven/solver.py`
  - runs the time-marching loop
  - manages AB2 state updates and boundary conditions
  - saves results and convergence history

- `src/lid_driven/poisson/` contains solver backends:
  - `sor.py` — lexicographic SOR with relaxation
  - `dct.py` — fast sine-transform Poisson solver
  - `multigrid.py` — multigrid Poisson solver

## Recommended modification points

If you want to modify or optimize the solver, these are the main entry points:

- `src/lid_driven/solver.py`
  - change timestep logic, checkpoint handling, convergence criteria, or output packaging

- `src/lid_driven/operators.py`
  - modify convection discretization, diffusion solve, Rhie–Chow pressure weighting, or projection formulas

- `src/lid_driven/poisson/base.py`
  - change the default solver selection logic or add new Poisson backends

- `src/lid_driven/poisson/sor.py`
  - tune `omega`, convergence test, or solver loop behavior

- `src/lid_driven/poisson/dct.py` and `src/lid_driven/poisson/multigrid.py`
  - switch to faster Poisson solvers for larger grids

- `scripts/plot_results.py`
  - control visualization styles, contour labels, streamlines, and output format

## Data shapes and indexing

The solver uses ghosted arrays of shape `(nx, ny)` where `nx` and `ny` include one ghost layer on each side. For the default config:

- `nx = ny = 130`
- physical cell centers = `128 x 128`
- face arrays:
  - `u_face` shape = `(129, 130)`
  - `v_face` shape = `(130, 129)`

Ghost cells are used only for boundary conditions; the physical domain is stored in indices `1:-1`.

## Notes on current implementation

- `up_face` / `vp_face` are used only as the previous-step face fluxes needed by AB2 convection. They are updated from the current face fluxes at the end of each timestep.
- `u_face` / `v_face` are reconstructed from `u`, `v`, and pressure in the Rhie–Chow step before the Poisson solve.
- `projection_response` is set to `dt` for the final velocity projection, while `rhie_chow_response` is a smaller approximate momentum diagonal coefficient used only for Rhie–Chow face reconstruction.

## Plotting

Use `scripts/plot_results.py` to visualize the final result file. It supports streamlines and vorticity contours with labels. For example:

```bash
python scripts/plot_results.py results/data/solution_Re100_130x130_dct.npz
```

## Troubleshooting

- If `lid_driven` is not found, make sure `PYTHONPATH=src` is set before running scripts or tests.
- If SOR is slow or not converging, try `dct` or `multigrid` via `scripts/run_cfd.py dct` or `scripts/run_cfd.py multigrid`.
- If you modify the solver, update the convergence tests in `tests/` and re-run `python -m pytest -q`.
