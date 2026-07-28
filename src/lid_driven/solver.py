import numpy as np

from .boundary import (
    apply_pressure_bc,
    apply_velocity_bc,
)
from .diagnostics import (
    compute_divergence,
    compute_velocity_error,
    get_max_velocity,
)
from .grid import initialize_fields
from .operators import (
    compute_u_rhs,
    compute_v_rhs,
    interpolate_velocity_faces,
    momentum_pressure_response,
    project_velocity,
    rhie_chow_faces,
    solve_u_diffusion_tdma,
    solve_v_diffusion_tdma,
    update_pressure,
)
from .poisson import solve_poisson


def run_simulation(config, checkpoint_callback=None):
    """Run the AB2/CN collocated-grid lid-driven-cavity solver.

    The numbered blocks deliberately follow the sibling staggered solver.
    Collocated-only operations are labelled 4-3a (Rhie--Chow face
    reconstruction) and the face-flux part of 4-6 (projection).
    """

    # ------------------------------------------------------------
    # 1. Load parameters
    # ------------------------------------------------------------
    nx = config.nx
    ny = config.ny
    dx = config.dx
    dy = config.dy
    dt = config.dt
    re = config.re
    u_lid = config.u_lid

    # ------------------------------------------------------------
    # 2. Initialize fields
    # ------------------------------------------------------------
    fields = initialize_fields(config)
    phi = fields["phi"]
    p = fields["p"]
    u = fields["u"]
    v = fields["v"]
    up = fields["up"]
    vp = fields["vp"]

    # Face-normal velocities carry continuity and convective mass flux.
    u_face = fields["u_face"]
    v_face = fields["v_face"]
    up_face = fields["up_face"]
    vp_face = fields["vp_face"]

    # ------------------------------------------------------------
    # 3. Apply initial boundary conditions
    # ------------------------------------------------------------
    u, v = apply_velocity_bc(u, v, u_lid)
    up, vp = apply_velocity_bc(up, vp, u_lid)
    p = apply_pressure_bc(p)

    u_face, v_face = interpolate_velocity_faces(u, v)
    up_face, vp_face = interpolate_velocity_faces(up, vp)

    # The same coefficient must be used by Rhie--Chow, Poisson scaling,
    # cell projection, and face projection.
    pressure_response = momentum_pressure_response(dx, dy, dt, re)

    error_history = []
    divergence_history = []
    pressure_residual_history = []
    timestep = -1
    interrupted = False

    # ------------------------------------------------------------
    # 4. Time marching loop
    # ------------------------------------------------------------
    try:
        for timestep in range(config.max_timestep):

            # --------------------------------------------------------
            # 4-1. Compute momentum RHS
            #       AB2 convection + explicit CN half + old pressure
            # --------------------------------------------------------
            rhsu = compute_u_rhs(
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
            )
            rhsv = compute_v_rhs(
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
            )

            # --------------------------------------------------------
            # 4-2. Solve implicit diffusion correction using TDMA
            # --------------------------------------------------------
            du = solve_u_diffusion_tdma(rhsu, dx, dy, dt, re)
            dv = solve_v_diffusion_tdma(rhsv, dx, dy, dt, re)

            # --------------------------------------------------------
            # 4-3. Intermediate cell-centred velocity
            # --------------------------------------------------------
            uhat = u + du
            vhat = v + dv
            uhat, vhat = apply_velocity_bc(uhat, vhat, u_lid)

            # --------------------------------------------------------
            # 4-3a. Collocated-only Rhie--Chow face interpolation
            # --------------------------------------------------------
            u_face_hat, v_face_hat = rhie_chow_faces(
                uhat, vhat, p, pressure_response, dx, dy
            )

            # --------------------------------------------------------
            # 4-4. Build pressure-correction Poisson RHS
            # --------------------------------------------------------
            poisson_rhs = compute_divergence(
                u_face_hat,
                v_face_hat,
                dx,
                dy,
                divisor=pressure_response,
            )

            # --------------------------------------------------------
            # 4-5. Solve pressure correction with selected solver
            #       Default: SOR, omega = 1.7
            # --------------------------------------------------------
            phi = solve_poisson(
                poisson_rhs, dx, dy, config, initial=phi
            )

            # --------------------------------------------------------
            # 4-6. Project cell velocity and face mass flux
            # --------------------------------------------------------
            un, vn, un_face, vn_face = project_velocity(
                uhat,
                vhat,
                u_face_hat,
                v_face_hat,
                phi,
                dx,
                dy,
                pressure_response,
            )
            un, vn = apply_velocity_bc(un, vn, u_lid)

            # --------------------------------------------------------
            # 4-7. Save previous fields and update current fields
            # --------------------------------------------------------
            up = u.copy()
            vp = v.copy()
            up_face = u_face.copy()
            vp_face = v_face.copy()

            u = un.copy()
            v = vn.copy()
            u_face = un_face.copy()
            v_face = vn_face.copy()

            u, v = apply_velocity_bc(u, v, u_lid)
            up, vp = apply_velocity_bc(up, vp, u_lid)

            # --------------------------------------------------------
            # 4-8. Increment physical pressure
            # --------------------------------------------------------
            p = update_pressure(p, phi)

            # --------------------------------------------------------
            # 4-9. Check velocity convergence and face mass balance
            # --------------------------------------------------------
            total_error = compute_velocity_error(u, v, up, vp)
            corrected_divergence = compute_divergence(
                u_face, v_face, dx, dy
            )
            divergence_error = float(np.max(
                np.abs(corrected_divergence[1:-1, 1:-1])
            ))

            # The Poisson residual is directly related to remaining face
            # divergence by the pressure-response coefficient.
            pressure_residual = divergence_error / pressure_response
            error_history.append(total_error)
            divergence_history.append(divergence_error)
            pressure_residual_history.append(pressure_residual)

            if timestep % 100 == 0:
                max_u, max_v = get_max_velocity(u, v)
                print(
                    f"[Step {timestep:7d}] "
                    f"max|u| = {max_u:.6f}, "
                    f"max|v| = {max_v:.6f}, "
                    f"error = {total_error:.6e}, "
                    f"div = {divergence_error:.6e}"
                )

            interval = config.checkpoint_interval
            if (
                checkpoint_callback is not None
                and interval > 0
                and (timestep + 1) % interval == 0
            ):
                checkpoint_callback(_build_results(
                    u,
                    v,
                    p,
                    phi,
                    u_face,
                    v_face,
                    error_history,
                    divergence_history,
                    pressure_residual_history,
                    pressure_response,
                    timestep,
                    interrupted=False,
                ))

            if (
                timestep > 5
                and total_error < config.velocity_tolerance
                and divergence_error < config.pressure_tolerance
            ):
                print(f"Converged at step {timestep}.")
                break

    except KeyboardInterrupt:
        interrupted = True
        print(f"\nInterrupted at step {timestep}. Saving current state.")

    # ------------------------------------------------------------
    # 5. Return results
    # ------------------------------------------------------------
    return _build_results(
        u,
        v,
        p,
        phi,
        u_face,
        v_face,
        error_history,
        divergence_history,
        pressure_residual_history,
        pressure_response,
        timestep,
        interrupted,
    )


def _build_results(
    u,
    v,
    p,
    phi,
    u_face,
    v_face,
    error_history,
    divergence_history,
    pressure_residual_history,
    pressure_response,
    timestep,
    interrupted,
):
    """Package cell fields, face fluxes, and convergence histories."""
    return {
        "u": u,
        "v": v,
        "p": p,
        "phi": phi,
        "u_face": u_face,
        "v_face": v_face,
        "error_history": np.asarray(error_history),
        "divergence_history": np.asarray(divergence_history),
        "pressure_residual_history": np.asarray(
            pressure_residual_history
        ),
        "pressure_response": pressure_response,
        "final_timestep": timestep,
        "interrupted": interrupted,
    }
