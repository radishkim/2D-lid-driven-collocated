import numpy as np

from .boundary import (
    apply_face_flux_bc,
    apply_pressure_bc,
    apply_velocity_bc,
)
from .diagnostics import compute_divergence
from .linalg import tdma


def cell_gradient(q, dx, dy):
    """Compute centred cell gradients of a ghosted scalar field."""
    gradient_x = np.zeros_like(q)
    gradient_y = np.zeros_like(q)
    gradient_x[1:-1, 1:-1] = (
        q[2:, 1:-1] - q[:-2, 1:-1]
    ) / (2.0 * dx)
    gradient_y[1:-1, 1:-1] = (
        q[1:-1, 2:] - q[1:-1, :-2]
    ) / (2.0 * dy)
    return gradient_x, gradient_y


def cell_laplacian(q, dx, dy):
    """Compute the five-point cell-centred Laplacian."""
    laplacian = np.zeros_like(q)
    centre = q[1:-1, 1:-1]
    laplacian[1:-1, 1:-1] = (
        (q[2:, 1:-1] - 2.0 * centre + q[:-2, 1:-1]) / dx**2
        + (q[1:-1, 2:] - 2.0 * centre + q[1:-1, :-2]) / dy**2
    )
    return laplacian


def interpolate_velocity_faces(u, v):
    """Linearly interpolate cell velocity to normal cell faces.

    The returned face arrays carry mass through the finite-volume faces.
    Closed-wall normal entries remain zero.  During time marching this linear
    interpolation is augmented by :func:`rhie_chow_faces`.
    """
    nx, ny = u.shape
    u_face = np.zeros((nx - 1, ny))
    v_face = np.zeros((nx, ny - 1))

    u_face[1:-1, 1:-1] = 0.5 * (
        u[1:-2, 1:-1] + u[2:-1, 1:-1]
    )
    v_face[1:-1, 1:-1] = 0.5 * (
        v[1:-1, 1:-2] + v[1:-1, 2:-1]
    )
    return apply_face_flux_bc(u_face, v_face)


def _convection_terms(u, v, u_face, v_face, dx, dy):
    """Return conservative convection of cell-centred u and v.

    ``u_face`` and ``v_face`` are the Rhie--Chow normal advecting velocities.
    The transported u/v values use centred averages, matching the centred
    convection used in the staggered reference.
    """
    convection_u = np.zeros_like(u)
    convection_v = np.zeros_like(v)
    centre_u = u[1:-1, 1:-1]
    centre_v = v[1:-1, 1:-1]

    u_e = 0.5 * (centre_u + u[2:, 1:-1])
    u_w = 0.5 * (centre_u + u[:-2, 1:-1])
    u_n = 0.5 * (centre_u + u[1:-1, 2:])
    u_s = 0.5 * (centre_u + u[1:-1, :-2])

    v_e = 0.5 * (centre_v + v[2:, 1:-1])
    v_w = 0.5 * (centre_v + v[:-2, 1:-1])
    v_n = 0.5 * (centre_v + v[1:-1, 2:])
    v_s = 0.5 * (centre_v + v[1:-1, :-2])

    east_flux = u_face[1:, 1:-1]
    west_flux = u_face[:-1, 1:-1]
    north_flux = v_face[1:-1, 1:]
    south_flux = v_face[1:-1, :-1]

    convection_u[1:-1, 1:-1] = (
        (east_flux * u_e - west_flux * u_w) / dx
        + (north_flux * u_n - south_flux * u_s) / dy
    )
    convection_v[1:-1, 1:-1] = (
        (east_flux * v_e - west_flux * v_w) / dx
        + (north_flux * v_n - south_flux * v_s) / dy
    )
    return convection_u, convection_v


def compute_u_rhs(
    u,
    v,
    up,
    vp,
    u_face,
    v_face,
    up_face,
    vp_face,
    p,
    dx,
    dy,
    dt,
    re,
):
    """Build the u-momentum correction RHS.

    The current and previous conservative convection terms form AB2:
    ``1.5*N^n - 0.5*N^(n-1)``.  At startup the current and previous fields are
    equal, so the same expression automatically reduces to first-order AB1.

    The explicit ``dt/Re*L(u)`` term and the implicit half-diffusion TDMA
    operator together reproduce the correction-form Crank--Nicolson method
    used by the staggered reference.  ``-dt*dp/dx`` is included because a
    collocated Rhie--Chow interpolation must know the old cell pressure term.
    """
    convection_u, _ = _convection_terms(
        u, v, u_face, v_face, dx, dy
    )
    previous_convection_u, _ = _convection_terms(
        up, vp, up_face, vp_face, dx, dy
    )
    diffusion_u = cell_laplacian(u, dx, dy)
    pressure_gradient_x, _ = cell_gradient(p, dx, dy)

    rhsu = np.zeros_like(u)
    rhsu[1:-1, 1:-1] = (
        -dt * (
            1.5 * convection_u[1:-1, 1:-1]
            - 0.5 * previous_convection_u[1:-1, 1:-1]
        )
        + dt / re * diffusion_u[1:-1, 1:-1]
        - dt * pressure_gradient_x[1:-1, 1:-1]
    )
    return rhsu


def compute_v_rhs(
    u,
    v,
    up,
    vp,
    u_face,
    v_face,
    up_face,
    vp_face,
    p,
    dx,
    dy,
    dt,
    re,
):
    """Build the v-momentum correction RHS using AB2 and CN splitting."""
    _, convection_v = _convection_terms(
        u, v, u_face, v_face, dx, dy
    )
    _, previous_convection_v = _convection_terms(
        up, vp, up_face, vp_face, dx, dy
    )
    diffusion_v = cell_laplacian(v, dx, dy)
    _, pressure_gradient_y = cell_gradient(p, dx, dy)

    rhsv = np.zeros_like(v)
    rhsv[1:-1, 1:-1] = (
        -dt * (
            1.5 * convection_v[1:-1, 1:-1]
            - 0.5 * previous_convection_v[1:-1, 1:-1]
        )
        + dt / re * diffusion_v[1:-1, 1:-1]
        - dt * pressure_gradient_y[1:-1, 1:-1]
    )
    return rhsv


def solve_diffusion_tdma(rhs, dx, dy, dt, re):
    """Solve one collocated momentum correction by two TDMA sweeps.

    This mirrors the staggered ``solve_u_diffusion_tdma`` and
    ``solve_v_diffusion_tdma`` functions.  Since collocated u and v have the
    same shape, one routine serves both components.
    """
    nx, ny = rhs.shape
    beta_x = dt / (2.0 * re * dx**2)
    beta_y = dt / (2.0 * re * dy**2)

    # First factor: (I - beta_x*delta_x) intermediate = rhs.
    a_x = np.full(nx, -beta_x)
    b_x = np.full(nx, 1.0 + 2.0 * beta_x)
    c_x = np.full(nx, -beta_x)
    b_x[1] += beta_x
    b_x[-2] += beta_x

    x_sweep = np.zeros_like(rhs)
    for iy in range(1, ny - 1):
        x_sweep[:, iy] = tdma(a_x, b_x, c_x, rhs[:, iy])

    # Second factor: (I - beta_y*delta_y) correction = intermediate.
    a_y = np.full(ny, -beta_y)
    b_y = np.full(ny, 1.0 + 2.0 * beta_y)
    c_y = np.full(ny, -beta_y)
    b_y[1] += beta_y
    b_y[-2] += beta_y

    correction = np.zeros_like(rhs)
    for ix in range(1, nx - 1):
        correction[ix, :] = tdma(
            a_y, b_y, c_y, x_sweep[ix, :]
        )
    return correction


def solve_u_diffusion_tdma(rhsu, dx, dy, dt, re):
    """Staggered-reference name for the collocated u correction solve."""
    return solve_diffusion_tdma(rhsu, dx, dy, dt, re)


def solve_v_diffusion_tdma(rhsv, dx, dy, dt, re):
    """Staggered-reference name for the collocated v correction solve."""
    return solve_diffusion_tdma(rhsv, dx, dy, dt, re)


def momentum_pressure_response(dx, dy, dt, re):
    """Return the approximate ``dt/a_P`` coefficient used by Rhie--Chow."""
    beta_x = dt / (2.0 * re * dx**2)
    beta_y = dt / (2.0 * re * dy**2)
    diagonal = (1.0 + 2.0 * beta_x) * (
        1.0 + 2.0 * beta_y
    )
    return dt / diagonal


def rhie_chow_faces(uhat, vhat, p, pressure_response, dx, dy):
    """Construct pressure-sensitive predicted face velocities.

    A linear average of cell predictors contains the wide-stencil interpolated
    cell pressure gradient.  Rhie--Chow restores that contribution and
    subtracts the compact adjacent-cell pressure difference.  Consequently a
    checkerboard pressure changes face flux and cannot decouple from
    continuity.
    """
    gradient_x, gradient_y = cell_gradient(p, dx, dy)
    u_face_hat, v_face_hat = interpolate_velocity_faces(uhat, vhat)
    d = pressure_response

    u_face_hat[1:-1, 1:-1] += d * (
        0.5 * (
            gradient_x[1:-2, 1:-1]
            + gradient_x[2:-1, 1:-1]
        )
        - (p[2:-1, 1:-1] - p[1:-2, 1:-1]) / dx
    )
    v_face_hat[1:-1, 1:-1] += d * (
        0.5 * (
            gradient_y[1:-1, 1:-2]
            + gradient_y[1:-1, 2:-1]
        )
        - (p[1:-1, 2:-1] - p[1:-1, 1:-2]) / dy
    )
    return apply_face_flux_bc(u_face_hat, v_face_hat)


def project_velocity(
    uhat,
    vhat,
    u_face_hat,
    v_face_hat,
    phi,
    dx,
    dy,
    pressure_response,
):
    """Project both collocated cell velocity and face mass flux."""
    d = pressure_response
    phi_gradient_x, phi_gradient_y = cell_gradient(phi, dx, dy)

    un = uhat.copy()
    vn = vhat.copy()
    un[1:-1, 1:-1] -= d * phi_gradient_x[1:-1, 1:-1]
    vn[1:-1, 1:-1] -= d * phi_gradient_y[1:-1, 1:-1]

    un_face = u_face_hat.copy()
    vn_face = v_face_hat.copy()
    un_face[1:-1, 1:-1] -= d * (
        phi[2:-1, 1:-1] - phi[1:-2, 1:-1]
    ) / dx
    vn_face[1:-1, 1:-1] -= d * (
        phi[1:-1, 2:-1] - phi[1:-1, 1:-2]
    ) / dy
    un_face, vn_face = apply_face_flux_bc(un_face, vn_face)
    return un, vn, un_face, vn_face


def project(
    uhat,
    vhat,
    u_face_hat,
    v_face_hat,
    phi,
    config,
    pressure_response=None,
):
    """Compatibility wrapper around :func:`project_velocity`."""
    d = config.dt if pressure_response is None else pressure_response
    return project_velocity(
        uhat,
        vhat,
        u_face_hat,
        v_face_hat,
        phi,
        config.dx,
        config.dy,
        d,
    )


def update_pressure(p, phi):
    """Increment pressure, remove its arbitrary mean, and refresh ghosts."""
    p_new = p.copy()
    p_new[1:-1, 1:-1] += phi[1:-1, 1:-1]
    p_new[1:-1, 1:-1] -= p_new[1:-1, 1:-1].mean()
    return apply_pressure_bc(p_new)


def face_divergence(u_face, v_face, dx, dy):
    """Return unscaled finite-volume face-flux divergence."""
    return compute_divergence(u_face, v_face, dx, dy)
