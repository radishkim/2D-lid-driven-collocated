import numpy as np

from lid_driven.operators import rhie_chow_faces


def test_checkerboard_pressure_is_visible_at_faces():
    nx = ny = 8
    shape = (nx + 2, ny + 2)
    p = np.zeros(shape)
    i, j = np.indices((nx, ny))
    p[1:-1, 1:-1] = (-1.0) ** (i + j)
    u = np.zeros(shape)
    v = np.zeros(shape)
    uf, vf = rhie_chow_faces(u, v, p, 0.01, 1.0 / nx, 1.0 / ny)
    assert np.max(np.abs(uf[1:-1, 1:-1])) > 0.0
    assert np.max(np.abs(vf[1:-1, 1:-1])) > 0.0
