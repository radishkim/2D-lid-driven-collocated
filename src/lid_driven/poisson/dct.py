import numpy as np
from scipy.fft import dctn, idctn

from .common import pack_inner, prepare_rhs


def solve_poisson_dct(rhs, dx, dy):
    """Directly invert the cell-centred Neumann Laplacian with a DCT-II."""
    compatible = prepare_rhs(rhs)
    inner_rhs = compatible[1:-1, 1:-1]
    nx, ny = inner_rhs.shape
    transformed = dctn(inner_rhs, type=2, norm="ortho")
    kx = np.arange(nx)[:, None]
    ky = np.arange(ny)[None, :]
    eigenvalues = (
        2.0 * (np.cos(np.pi * kx / nx) - 1.0) / dx**2
        + 2.0 * (np.cos(np.pi * ky / ny) - 1.0) / dy**2
    )
    eigenvalues[0, 0] = 1.0
    transformed /= eigenvalues
    transformed[0, 0] = 0.0
    return pack_inner(idctn(transformed, type=2, norm="ortho"), rhs)
