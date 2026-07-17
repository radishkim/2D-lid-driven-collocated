import numpy as np

from .common import apply_laplacian_inner, pack_inner, prepare_rhs


def _smooth(phi, rhs, dx, dy, omega, iterations):
    denominator = 2.0 / dx**2 + 2.0 / dy**2
    for _ in range(iterations):
        padded = np.pad(phi, 1, mode="edge")
        jacobi = (
            (padded[2:, 1:-1] + padded[:-2, 1:-1]) / dx**2
            + (padded[1:-1, 2:] + padded[1:-1, :-2]) / dy**2
            - rhs
        ) / denominator
        phi = (1.0 - omega) * phi + omega * jacobi
        phi -= phi.mean()
    return phi


def _restrict(fine):
    rows = (fine.shape[0] + 1) // 2
    cols = (fine.shape[1] + 1) // 2
    coarse = np.empty((rows, cols), dtype=fine.dtype)
    for i in range(rows):
        for j in range(cols):
            coarse[i, j] = fine[
                2 * i:min(2 * i + 2, fine.shape[0]),
                2 * j:min(2 * j + 2, fine.shape[1]),
            ].mean()
    coarse -= coarse.mean()
    return coarse


def _prolong(coarse, shape):
    coarse_x = (np.arange(coarse.shape[0]) + 0.5) / coarse.shape[0]
    coarse_y = (np.arange(coarse.shape[1]) + 0.5) / coarse.shape[1]
    fine_x = (np.arange(shape[0]) + 0.5) / shape[0]
    fine_y = (np.arange(shape[1]) + 0.5) / shape[1]
    temp = np.empty((shape[0], coarse.shape[1]))
    for j in range(coarse.shape[1]):
        temp[:, j] = np.interp(fine_x, coarse_x, coarse[:, j])
    fine = np.empty(shape)
    for i in range(shape[0]):
        fine[i, :] = np.interp(fine_y, coarse_y, temp[i, :])
    fine -= fine.mean()
    return fine


def _v_cycle(phi, rhs, dx, dy, pre, post, omega):
    if min(rhs.shape) <= 4:
        return _smooth(phi, rhs, dx, dy, omega, 80)
    phi = _smooth(phi, rhs, dx, dy, omega, pre)
    residual = rhs - apply_laplacian_inner(phi, dx, dy)
    coarse_rhs = _restrict(residual)
    error = _v_cycle(
        np.zeros_like(coarse_rhs), coarse_rhs, 2.0 * dx, 2.0 * dy,
        pre, post, omega,
    )
    phi += _prolong(error, phi.shape)
    phi -= phi.mean()
    return _smooth(phi, rhs, dx, dy, omega, post)


def solve_poisson_multigrid(
    rhs, dx, dy, tolerance, max_cycles, pre_smooth=3,
    post_smooth=3, omega=0.8, initial=None,
):
    """Solve the Neumann problem with geometric multigrid V-cycles."""
    compatible = prepare_rhs(rhs)
    inner_rhs = compatible[1:-1, 1:-1]
    if initial is None:
        phi = np.zeros_like(inner_rhs)
    else:
        phi = initial[1:-1, 1:-1].copy()
        phi -= phi.mean()
    for _ in range(max_cycles):
        phi = _v_cycle(
            phi, inner_rhs, dx, dy, pre_smooth, post_smooth, omega
        )
        residual = inner_rhs - apply_laplacian_inner(phi, dx, dy)
        if np.max(np.abs(residual)) <= tolerance:
            break
    return pack_inner(phi, rhs)
