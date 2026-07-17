import numpy as np

from ..boundary import apply_pressure_bc
from .common import apply_laplacian_inner, prepare_rhs


def solve_poisson_sor(rhs, dx, dy, omega, tolerance, max_iter, initial=None):
    """Solve the cell-centred Neumann problem with lexicographic SOR."""
    compatible = prepare_rhs(rhs)
    phi = np.zeros_like(rhs) if initial is None else initial.copy()
    phi[1:-1, 1:-1] -= phi[1:-1, 1:-1].mean()
    idx2, idy2 = 1.0 / dx**2, 1.0 / dy**2
    denominator = 2.0 * idx2 + 2.0 * idy2

    for _ in range(max_iter):
        apply_pressure_bc(phi)
        for i in range(1, phi.shape[0] - 1):
            for j in range(1, phi.shape[1] - 1):
                gs = (
                    idx2 * (phi[i + 1, j] + phi[i - 1, j])
                    + idy2 * (phi[i, j + 1] + phi[i, j - 1])
                    - compatible[i, j]
                ) / denominator
                phi[i, j] += omega * (gs - phi[i, j])
        phi[1:-1, 1:-1] -= phi[1:-1, 1:-1].mean()
        residual = compatible[1:-1, 1:-1] - apply_laplacian_inner(
            phi[1:-1, 1:-1], dx, dy
        )
        if np.max(np.abs(residual)) <= tolerance:
            break
    apply_pressure_bc(phi)
    return phi
