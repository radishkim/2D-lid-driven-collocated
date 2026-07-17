import numpy as np

from ..boundary import apply_pressure_bc


def prepare_rhs(rhs):
    out = rhs.copy()
    out[1:-1, 1:-1] -= out[1:-1, 1:-1].mean()
    return out


def apply_laplacian_inner(phi, dx, dy):
    """Apply the cell-centred Neumann Laplacian to an unghosted array."""
    padded = np.pad(phi, 1, mode="edge")
    return (
        (padded[2:, 1:-1] - 2.0 * phi + padded[:-2, 1:-1]) / dx**2
        + (padded[1:-1, 2:] - 2.0 * phi + padded[1:-1, :-2]) / dy**2
    )


def pack_inner(inner, template):
    out = np.zeros_like(template)
    out[1:-1, 1:-1] = inner - inner.mean()
    return apply_pressure_bc(out)
