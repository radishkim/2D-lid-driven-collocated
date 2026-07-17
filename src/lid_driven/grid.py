import numpy as np


def cell_coordinates(config):
    """Return cell-centre coordinates, excluding ghost cells."""
    x = (np.arange(config.nx) + 0.5) * config.dx
    y = (np.arange(config.ny) + 0.5) * config.dy
    return x, y


def initialize_fields(config):
    """Allocate collocated fields with one ghost-cell layer."""
    shape = (config.nx + 2, config.ny + 2)
    return {
        "u": np.zeros(shape),
        "v": np.zeros(shape),
        "p": np.zeros(shape),
        "phi": np.zeros(shape),
        "u_face": np.zeros((config.nx + 1, config.ny + 2)),
        "v_face": np.zeros((config.nx + 2, config.ny + 1)),
    }
