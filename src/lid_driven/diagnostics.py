import numpy as np


def compute_velocity_error(u, v, up, vp):
    """Compute the staggered-reference Frobenius velocity-change norm.

    Ghost cells are excluded because their values are determined algebraically
    from the physical-cell values and wall conditions.
    """
    error_u = np.linalg.norm(
        u[1:-1, 1:-1] - up[1:-1, 1:-1], ord="fro"
    )
    error_v = np.linalg.norm(
        v[1:-1, 1:-1] - vp[1:-1, 1:-1], ord="fro"
    )
    return float(np.sqrt(error_u**2 + error_v**2))


def compute_divergence(u_face, v_face, dx, dy, divisor=1.0):
    """Compute face-flux divergence on the collocated physical cells.

    ``divisor`` is one for a mass-conservation diagnostic.  Passing the
    momentum pressure-response coefficient produces the RHS of
    ``Laplacian(phi) = div(U_face_hat)/divisor``.
    """
    nx = u_face.shape[0] + 1
    ny = v_face.shape[1] + 1
    divergence = np.zeros((nx, ny))
    divergence[1:-1, 1:-1] = (
        (u_face[1:, 1:-1] - u_face[:-1, 1:-1]) / dx
        + (v_face[1:-1, 1:] - v_face[1:-1, :-1]) / dy
    ) / divisor
    return divergence


def get_max_velocity(u, v):
    """Return maximum absolute physical-cell velocity components."""
    max_u = np.max(np.abs(u[1:-1, 1:-1]))
    max_v = np.max(np.abs(v[1:-1, 1:-1]))
    return float(max_u), float(max_v)
