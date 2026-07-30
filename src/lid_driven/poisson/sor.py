import numpy as np


def solve_poisson_sor(
    rhs,
    dx,
    dy,
    omega,
    tolerance,
    max_iter,
    initial=None,
):
    """Solve ``Laplacian(phi) = rhs`` using lexicographic SOR.

    This implementation intentionally follows the sibling staggered solver.
    The pressure correction has homogeneous-Neumann conditions on every wall.
    Therefore the interior RHS mean is removed for compatibility and the
    arbitrary mean of ``phi`` is removed after every SOR sweep.

    The algorithm performs Gauss-Seidel updates with relaxation parameter
    ``omega`` and checks the maximum update magnitude for convergence.
    """
    compatible_rhs = rhs.copy()
    compatible_rhs[1:-1, 1:-1] -= (
        compatible_rhs[1:-1, 1:-1].mean()
    )

    phi = np.zeros_like(rhs) if initial is None else initial.copy()
    phi -= phi[1:-1, 1:-1].mean()

    dx2 = dx * dx
    dy2 = dy * dy
    coefficient = 1.0 / (2.0 / dx2 + 2.0 / dy2)

    for _ in range(max_iter):
        max_update = 0.0

        for i in range(1, rhs.shape[0] - 1):
            for j in range(1, rhs.shape[1] - 1):
                old_value = phi[i, j]
                gauss_seidel_value = coefficient * (
                    (phi[i + 1, j] + phi[i - 1, j]) / dx2
                    + (phi[i, j + 1] + phi[i, j - 1]) / dy2
                    - compatible_rhs[i, j]
                )
                phi[i, j] = (
                    (1.0 - omega) * old_value
                    + omega * gauss_seidel_value
                )
                max_update = max(
                    max_update, abs(phi[i, j] - old_value)
                )

        # Homogeneous-Neumann boundary conditions.
        phi[0, :] = phi[1, :]
        phi[-1, :] = phi[-2, :]
        phi[:, 0] = phi[:, 1]
        phi[:, -1] = phi[:, -2]

        # Fix the arbitrary constant null mode.
        phi -= phi[1:-1, 1:-1].mean()

        if max_update < tolerance:
            laplacian = (
                (phi[2:, 1:-1] - 2.0 * phi[1:-1, 1:-1]
                 + phi[:-2, 1:-1]) / dx2
                + (phi[1:-1, 2:] - 2.0 * phi[1:-1, 1:-1]
                   + phi[1:-1, :-2]) / dy2
            )
            residual = (
                compatible_rhs[1:-1, 1:-1] - laplacian
            )
            if np.max(np.abs(residual)) < tolerance:
                break
    return phi
