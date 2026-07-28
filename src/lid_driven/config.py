from dataclasses import dataclass


@dataclass
class SimulationConfig:
    """Configuration for the collocated lid-driven cavity simulation.

    The values intentionally follow the sibling staggered-grid project.
    ``nx`` and ``ny`` are full cell-field array sizes including one ghost
    layer on every wall.  Thus ``130 x 130`` stores ``128 x 128`` physical
    cell centres.
    """

    # Domain limits
    x0: float = 0.0
    xmax: float = 1.0
    y0: float = 0.0
    ymax: float = 1.0

    # Full array size including two ghost cells per coordinate direction
    nx: int = 130
    ny: int = 130

    # Physical and time-marching parameters
    re: float = 100.0
    dt: float = 0.005
    max_timestep: int = 1_000_000
    checkpoint_interval: int = 1000

    # Convergence criteria
    velocity_tolerance: float = 1.0e-5
    pressure_tolerance: float = 1.0e-5

    # Moving north-wall velocity
    u_lid: float = 1.0

    # Pressure Poisson solver; requested default is SOR
    poisson_solver: str = "sor"

    # SOR parameters
    sor_omega: float = 1.7
    sor_tolerance: float = 1.0e-5
    sor_max_iter: int = 1000

    # Existing optional multigrid parameters
    multigrid_tolerance: float = 1.0e-5
    multigrid_max_cycles: int = 100
    multigrid_pre_smooth: int = 3
    multigrid_post_smooth: int = 3
    multigrid_omega: float = 0.8

    @property
    def physical_nx(self):
        """Number of physical cell centres in x."""
        return self.nx - 2

    @property
    def physical_ny(self):
        """Number of physical cell centres in y."""
        return self.ny - 2

    @property
    def dx(self):
        """Uniform distance between neighbouring x-direction cell centres."""
        return (self.xmax - self.x0) / self.physical_nx

    @property
    def dy(self):
        """Uniform distance between neighbouring y-direction cell centres."""
        return (self.ymax - self.y0) / self.physical_ny
