import numpy as np


def create_grid(config):
    """Create physical cell-centre coordinates for plotting.

    Ghost values impose wall boundary conditions and do not have physical
    plotting coordinates, so the returned arrays have lengths ``nx-2`` and
    ``ny-2``.
    """
    x = config.x0 + (np.arange(config.nx - 2) + 0.5) * config.dx
    y = config.y0 + (np.arange(config.ny - 2) + 0.5) * config.dy
    return x, y


def cell_coordinates(config):
    """Compatibility alias used by the existing run script."""
    return create_grid(config)


def initialize_fields(config):
    """Initialize collocated cell variables and reconstructed face fluxes.

    Returns
    -------
    fields : dict
        ``u, v, p, phi``
            Cell-centred arrays of shape ``(nx, ny)`` including ghosts.
        ``up, vp``
            Previous-step cell velocities needed by AB2 convection.
        ``du, dv``
            Momentum corrections returned by the two TDMA sweeps.
        ``un, vn``
            Projected next-step cell velocities.
        ``uhat, vhat``
            Intermediate cell velocities before pressure projection.
        ``u_face, v_face``
            Corrected face-normal fluxes used by continuity and convection.
        ``up_face, vp_face``
            Previous-step face fluxes needed by AB2 convection.
    """
    nx, ny = config.nx, config.ny
    cell_shape = (nx, ny)

    fields = {
        "phi": np.zeros(cell_shape),
        "p": np.zeros(cell_shape),
        "u": np.zeros(cell_shape),
        "v": np.zeros(cell_shape),
        "up": np.zeros(cell_shape),
        "vp": np.zeros(cell_shape),
        "du": np.zeros(cell_shape),
        "dv": np.zeros(cell_shape),
        "un": np.zeros(cell_shape),
        "vn": np.zeros(cell_shape),
        "uhat": np.zeros(cell_shape),
        "vhat": np.zeros(cell_shape),
        "u_face": np.zeros((nx - 1, ny)),
        "v_face": np.zeros((nx, ny - 1)),
        "up_face": np.zeros((nx - 1, ny)),
        "vp_face": np.zeros((nx, ny - 1)),
    }
    return fields
