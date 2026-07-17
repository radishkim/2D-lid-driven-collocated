def apply_velocity_bc(u, v, u_lid):
    """Apply no-slip walls and a moving north lid through ghost values."""
    u[0, 1:-1] = -u[1, 1:-1]
    u[-1, 1:-1] = -u[-2, 1:-1]
    u[1:-1, 0] = -u[1:-1, 1]
    u[1:-1, -1] = 2.0 * u_lid - u[1:-1, -2]

    v[0, 1:-1] = -v[1, 1:-1]
    v[-1, 1:-1] = -v[-2, 1:-1]
    v[1:-1, 0] = -v[1:-1, 1]
    v[1:-1, -1] = -v[1:-1, -2]

    # Corners do not enter an interior stencil; averaging keeps them bounded.
    for field in (u, v):
        field[0, 0] = 0.5 * (field[1, 0] + field[0, 1])
        field[0, -1] = 0.5 * (field[1, -1] + field[0, -2])
        field[-1, 0] = 0.5 * (field[-2, 0] + field[-1, 1])
        field[-1, -1] = 0.5 * (field[-2, -1] + field[-1, -2])
    return u, v


def apply_pressure_bc(p):
    """Apply homogeneous Neumann pressure boundary conditions."""
    p[0, 1:-1] = p[1, 1:-1]
    p[-1, 1:-1] = p[-2, 1:-1]
    p[1:-1, 0] = p[1:-1, 1]
    p[1:-1, -1] = p[1:-1, -2]
    p[0, 0] = p[1, 1]
    p[0, -1] = p[1, -2]
    p[-1, 0] = p[-2, 1]
    p[-1, -1] = p[-2, -2]
    return p
