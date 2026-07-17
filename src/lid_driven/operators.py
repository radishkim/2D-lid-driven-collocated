import numpy as np

from .boundary import apply_pressure_bc


def cell_gradient(q, dx, dy):
    """Return centred cell gradients for a ghosted scalar field."""
    gx = np.zeros_like(q)
    gy = np.zeros_like(q)
    gx[1:-1, 1:-1] = (q[2:, 1:-1] - q[:-2, 1:-1]) / (2.0 * dx)
    gy[1:-1, 1:-1] = (q[1:-1, 2:] - q[1:-1, :-2]) / (2.0 * dy)
    return gx, gy


def interpolate_velocity_faces(u, v):
    """Linearly interpolate cell velocities to faces, with impermeable walls."""
    nx = u.shape[0] - 2
    ny = u.shape[1] - 2
    uf = np.zeros((nx + 1, ny + 2), dtype=u.dtype)
    vf = np.zeros((nx + 2, ny + 1), dtype=v.dtype)
    uf[1:nx, 1:-1] = 0.5 * (u[1:nx, 1:-1] + u[2:nx + 1, 1:-1])
    vf[1:-1, 1:ny] = 0.5 * (v[1:-1, 1:ny] + v[1:-1, 2:ny + 1])
    return uf, vf


def momentum_predictor(u, v, p, u_face, v_face, config):
    """Advance cell velocities explicitly using conservative convection."""
    nx, ny = config.nx, config.ny
    dx, dy, dt, nu = config.dx, config.dy, config.dt, config.viscosity

    uc = u[1:nx + 1, 1:ny + 1]
    vc = v[1:nx + 1, 1:ny + 1]

    ue = 0.5 * (u[1:nx + 1, 1:ny + 1] + u[2:nx + 2, 1:ny + 1])
    uw = 0.5 * (u[1:nx + 1, 1:ny + 1] + u[0:nx, 1:ny + 1])
    un = 0.5 * (u[1:nx + 1, 1:ny + 1] + u[1:nx + 1, 2:ny + 2])
    us = 0.5 * (u[1:nx + 1, 1:ny + 1] + u[1:nx + 1, 0:ny])
    ve = 0.5 * (v[1:nx + 1, 1:ny + 1] + v[2:nx + 2, 1:ny + 1])
    vw = 0.5 * (v[1:nx + 1, 1:ny + 1] + v[0:nx, 1:ny + 1])
    vn = 0.5 * (v[1:nx + 1, 1:ny + 1] + v[1:nx + 1, 2:ny + 2])
    vs = 0.5 * (v[1:nx + 1, 1:ny + 1] + v[1:nx + 1, 0:ny])

    conv_u = (
        (u_face[1:nx + 1, 1:ny + 1] * ue - u_face[0:nx, 1:ny + 1] * uw) / dx
        + (v_face[1:nx + 1, 1:ny + 1] * un - v_face[1:nx + 1, 0:ny] * us) / dy
    )
    conv_v = (
        (u_face[1:nx + 1, 1:ny + 1] * ve - u_face[0:nx, 1:ny + 1] * vw) / dx
        + (v_face[1:nx + 1, 1:ny + 1] * vn - v_face[1:nx + 1, 0:ny] * vs) / dy
    )

    lap_u = (
        (u[2:nx + 2, 1:ny + 1] - 2.0 * uc + u[0:nx, 1:ny + 1]) / dx**2
        + (u[1:nx + 1, 2:ny + 2] - 2.0 * uc + u[1:nx + 1, 0:ny]) / dy**2
    )
    lap_v = (
        (v[2:nx + 2, 1:ny + 1] - 2.0 * vc + v[0:nx, 1:ny + 1]) / dx**2
        + (v[1:nx + 1, 2:ny + 2] - 2.0 * vc + v[1:nx + 1, 0:ny]) / dy**2
    )
    grad_px, grad_py = cell_gradient(p, dx, dy)

    u_star = u.copy()
    v_star = v.copy()
    u_star[1:-1, 1:-1] = uc + dt * (-conv_u + nu * lap_u - grad_px[1:-1, 1:-1])
    v_star[1:-1, 1:-1] = vc + dt * (-conv_v + nu * lap_v - grad_py[1:-1, 1:-1])
    return u_star, v_star


def rhie_chow_faces(u_star, v_star, p, dt, dx, dy):
    """Build pressure-sensitive predicted face velocities.

    The pressure term subtracts the compact face gradient and restores the
    interpolated cell gradient already included in the momentum predictor.
    """
    nx = u_star.shape[0] - 2
    ny = u_star.shape[1] - 2
    grad_px, grad_py = cell_gradient(p, dx, dy)
    uf, vf = interpolate_velocity_faces(u_star, v_star)

    uf[1:nx, 1:ny + 1] += dt * (
        0.5 * (grad_px[1:nx, 1:ny + 1] + grad_px[2:nx + 1, 1:ny + 1])
        - (p[2:nx + 1, 1:ny + 1] - p[1:nx, 1:ny + 1]) / dx
    )
    vf[1:nx + 1, 1:ny] += dt * (
        0.5 * (grad_py[1:nx + 1, 1:ny] + grad_py[1:nx + 1, 2:ny + 1])
        - (p[1:nx + 1, 2:ny + 1] - p[1:nx + 1, 1:ny]) / dy
    )
    return uf, vf


def face_divergence(u_face, v_face, dx, dy):
    """Return a ghosted cell field containing face-flux divergence."""
    nx = u_face.shape[0] - 1
    ny = v_face.shape[1] - 1
    div = np.zeros((nx + 2, ny + 2), dtype=u_face.dtype)
    div[1:-1, 1:-1] = (
        (u_face[1:nx + 1, 1:ny + 1] - u_face[0:nx, 1:ny + 1]) / dx
        + (v_face[1:nx + 1, 1:ny + 1] - v_face[1:nx + 1, 0:ny]) / dy
    )
    return div


def project(u_star, v_star, u_face_star, v_face_star, phi, config):
    """Correct cell velocities and the continuity-carrying face fluxes."""
    nx, ny = config.nx, config.ny
    gx, gy = cell_gradient(phi, config.dx, config.dy)
    u_new = u_star.copy()
    v_new = v_star.copy()
    u_new[1:-1, 1:-1] -= config.dt * gx[1:-1, 1:-1]
    v_new[1:-1, 1:-1] -= config.dt * gy[1:-1, 1:-1]

    uf = u_face_star.copy()
    vf = v_face_star.copy()
    uf[1:nx, 1:ny + 1] -= config.dt * (
        phi[2:nx + 1, 1:ny + 1] - phi[1:nx, 1:ny + 1]
    ) / config.dx
    vf[1:nx + 1, 1:ny] -= config.dt * (
        phi[1:nx + 1, 2:ny + 1] - phi[1:nx + 1, 1:ny]
    ) / config.dy
    return u_new, v_new, uf, vf


def update_pressure(p, phi):
    """Increment pressure, fix its arbitrary mean, and refresh ghosts."""
    p_new = p.copy()
    p_new[1:-1, 1:-1] += phi[1:-1, 1:-1]
    p_new[1:-1, 1:-1] -= p_new[1:-1, 1:-1].mean()
    return apply_pressure_bc(p_new)
