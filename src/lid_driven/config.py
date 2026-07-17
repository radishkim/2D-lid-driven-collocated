from dataclasses import dataclass


@dataclass
class SimulationConfig:
    """Physical and numerical settings for a unit-square cavity."""

    nx: int = 64
    ny: int = 64
    length_x: float = 1.0
    length_y: float = 1.0
    re: float = 100.0
    dt: float = 0.002
    u_lid: float = 1.0
    max_timestep: int = 100_000
    velocity_tolerance: float = 1.0e-7
    report_interval: int = 100
    checkpoint_interval: int = 1000

    poisson_solver: str = "dct"
    poisson_tolerance: float = 1.0e-8
    sor_omega: float = 1.7
    sor_max_iter: int = 20_000
    multigrid_max_cycles: int = 200
    multigrid_pre_smooth: int = 3
    multigrid_post_smooth: int = 3
    multigrid_omega: float = 0.8

    def __post_init__(self):
        if self.nx < 4 or self.ny < 4:
            raise ValueError("nx and ny must both be at least 4")
        if self.re <= 0.0 or self.dt <= 0.0:
            raise ValueError("re and dt must be positive")
        if not 0.0 < self.sor_omega < 2.0:
            raise ValueError("sor_omega must satisfy 0 < omega < 2")
        if not 0.0 < self.multigrid_omega <= 1.0:
            raise ValueError("multigrid_omega must satisfy 0 < omega <= 1")
        if self.poisson_solver.lower() not in {"sor", "dct", "multigrid"}:
            raise ValueError("poisson_solver must be sor, dct, or multigrid")

    @property
    def dx(self) -> float:
        return self.length_x / self.nx

    @property
    def dy(self) -> float:
        return self.length_y / self.ny

    @property
    def viscosity(self) -> float:
        return self.u_lid * self.length_x / self.re
