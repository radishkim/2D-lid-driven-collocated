from .dct import solve_poisson_dct
from .multigrid import solve_poisson_multigrid
from .sor import solve_poisson_sor


def solve_poisson(rhs, dx, dy, config, initial=None):
    """Dispatch a homogeneous-Neumann Poisson solve.

    The actual solver is selected from configuration: either a fast direct
    DCT solver, an iterative SOR solver, or a multigrid method.
    """
    name = config.poisson_solver.lower()
    if name == "dct":
        return solve_poisson_dct(rhs, dx, dy)
    if name == "sor":
        return solve_poisson_sor(
            rhs, dx, dy, config.sor_omega, config.sor_tolerance,
            config.sor_max_iter, initial,
        )
    if name == "multigrid":
        return solve_poisson_multigrid(
            rhs, dx, dy, config.multigrid_tolerance,
            config.multigrid_max_cycles, config.multigrid_pre_smooth,
            config.multigrid_post_smooth, config.multigrid_omega, initial,
        )
    raise ValueError(f"Unknown Poisson solver: {config.poisson_solver!r}")
