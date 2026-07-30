def apply_velocity_bc(u, v, u_lid):
    """Apply lid-driven-cavity wall conditions through ghost values.

    Both velocity components live at cell centres. A Dirichlet wall value
    ``q_wall`` midway between a ghost and its neighbouring physical cell is
    imposed by ``q_ghost = 2*q_wall - q_inside``.

    Ghost values are used to enforce wall boundary conditions in the
    finite-volume stencils without explicitly modifying the internal field.
    """
    # West/east no-slip walls: u_wall = v_wall = 0.
    u[0, 1:-1] = -u[1, 1:-1]
    u[-1, 1:-1] = -u[-2, 1:-1]
    v[0, 1:-1] = -v[1, 1:-1]
    v[-1, 1:-1] = -v[-2, 1:-1]

    # South no-slip wall.
    u[1:-1, 0] = -u[1:-1, 1]
    v[1:-1, 0] = -v[1:-1, 1]

    # North moving lid: tangential u = u_lid and normal v = 0.
    u[1:-1, -1] = 2.0 * u_lid - u[1:-1, -2]
    v[1:-1, -1] = -v[1:-1, -2]

    # Corner ghosts are set by averaging adjacent ghost/physical values.
    # These corners are not used in the interior five-point stencils, but they
    # keep the ghost layer consistent and avoid invalid values.
    for field in (u, v):
        field[0, 0] = 0.5 * (field[1, 0] + field[0, 1])
        field[0, -1] = 0.5 * (field[1, -1] + field[0, -2])
        field[-1, 0] = 0.5 * (field[-2, 0] + field[-1, 1])
        field[-1, -1] = 0.5 * (field[-2, -1] + field[-1, -2])
    return u, v


def apply_pressure_bc(p):
    """Apply homogeneous-Neumann pressure conditions on every wall."""
    p[0, 1:-1] = p[1, 1:-1]
    p[-1, 1:-1] = p[-2, 1:-1]
    p[1:-1, 0] = p[1:-1, 1]
    p[1:-1, -1] = p[1:-1, -2]
    p[0, 0] = p[1, 1]
    p[0, -1] = p[1, -2]
    p[-1, 0] = p[-2, 1]
    p[-1, -1] = p[-2, -2]
    return p


def apply_face_flux_bc(u_face, v_face):
    """Set closed-cavity wall-normal fluxes exactly to zero."""
    u_face[0, :] = 0.0
    u_face[-1, :] = 0.0
    v_face[:, 0] = 0.0
    v_face[:, -1] = 0.0
    return u_face, v_face
