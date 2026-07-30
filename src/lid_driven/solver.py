import time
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
    compute_momentum_rhs,
    interpolate_velocity_faces,
    momentum_pressure_response,
    project_velocity,
    rhie_chow_faces,
    solve_diffusion_tdma,
    update_pressure,
)
from .poisson import solve_poisson


def run_simulation(config, checkpoint_callback=None):
    """Run the AB2/CN collocated-grid lid-driven-cavity solver.

    The numbered blocks deliberately follow the sibling staggered solver.
    Collocated-only operations are labelled 4-3a (Rhie--Chow face
    reconstruction) and the face-flux part of 4-6 (projection).

    The solver advances the velocity field using AB2 convection and an
    implicit diffusion correction, then enforces continuity with a pressure
    correction from a Poisson solve.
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
    # Allocate all collocated velocity, pressure, and face-flux arrays
    # including ghost layers for boundary condition enforcement.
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

    # ------------------------------------------------------------
    # 3. Apply initial boundary conditions
    # ------------------------------------------------------------
    # Set ghost values for velocity and pressure before the time loop.
    u, v = apply_velocity_bc(u, v, u_lid)
    up, vp = apply_velocity_bc(up, vp, u_lid)
    p = apply_pressure_bc(p)

    # Interpolate cell velocities to face locations for convection.
    u_face, v_face = interpolate_velocity_faces(u, v)
    up_face, vp_face = interpolate_velocity_faces(up, vp)

    # Rhie--Chow uses a local approximation to the inverse momentum
    # diagonal.  The physical projection, however, comes from
    # du/dt = -grad(phi), so its response coefficient is exactly dt.
    # Reusing the smaller Rhie--Chow coefficient for the projection makes
    # phi too large before p <- p + phi and destabilises the next momentum
    # step through its -dt*grad(p) term.
    rhie_chow_response = momentum_pressure_response(dx, dy, dt, re)
    projection_response = dt

    error_history = []
    divergence_history = []
    pressure_residual_history = []
    timestep = -1
    interrupted = False

    start_time = time.perf_counter()
    last_report_time = start_time

    # ------------------------------------------------------------
    # 4. Time marching loop
    # ------------------------------------------------------------
    # Each step performs a predictor-corrector sequence with a pressure
    # projection to preserve incompressibility.
    try:
        for timestep in range(config.max_timestep):

            # --------------------------------------------------------
            # 4-1. Compute momentum RHS
            #       AB2 convection + explicit CN half + old pressure
            # --------------------------------------------------------
            rhsu, rhsv = compute_momentum_rhs(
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
            du = solve_diffusion_tdma(rhsu, dx, dy, dt, re)
            dv = solve_diffusion_tdma(rhsv, dx, dy, dt, re)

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
                uhat, vhat, p, rhie_chow_response, dx, dy
            )

            # --------------------------------------------------------
            # 4-4. Build pressure-correction Poisson RHS
            # --------------------------------------------------------
            # The divergence of the predicted face fluxes is the source term for
            # the Poisson equation. The projection response scales the RHS so
            # that phi is the correct pressure correction for the velocity step.
            poisson_rhs = compute_divergence(
                u_face_hat,
                v_face_hat,
                dx,
                dy,
                divisor=projection_response,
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
                projection_response,
            )
            un, vn = apply_velocity_bc(un, vn, u_lid)

            # --------------------------------------------------------
            # 4-7. Save previous fields and update current fields
            # --------------------------------------------------------
            # The previous step values are required by AB2 convection in the
            # next iteration. Face fluxes for the previous step are the current
            # projected face fluxes before they are replaced.
            up = u
            vp = v
            up_face = u_face
            vp_face = v_face

            # Update the current state to the newly projected velocities.
            u = un
            v = vn
            u_face = un_face
            v_face = vn_face

            # --------------------------------------------------------
            # 4-8. Increment physical pressure
            # --------------------------------------------------------
            # The pressure correction phi is added to the physical pressure field.
            # The pressure mean is removed inside update_pressure to keep the
            # Neumann problem well-posed.
            p = update_pressure(p, phi)

            # --------------------------------------------------------
            # 4-9. Check velocity convergence and face mass balance
            # --------------------------------------------------------
            # Monitor the change from the previous step and the residual
            # divergence of the projected face fluxes.
            total_error = compute_velocity_error(u, v, up, vp)
            corrected_divergence = compute_divergence(
                u_face, v_face, dx, dy
            )
            divergence_error = float(np.max(
                np.abs(corrected_divergence[1:-1, 1:-1])
            ))

            # The Poisson residual is directly related to remaining face
            # divergence by the pressure-response coefficient.
            pressure_residual = divergence_error / projection_response
            error_history.append(total_error)
            divergence_history.append(divergence_error)
            pressure_residual_history.append(pressure_residual)

            if timestep % 100 == 0:
                current_time = time.perf_counter()
                interval_time = current_time - last_report_time
                total_elapsed = current_time - start_time
                last_report_time = current_time
                max_u, max_v = get_max_velocity(u, v)
                print(
                    f"[Step {timestep:7d}] "
                    f"time = {total_elapsed:.3f}s, "
                    f"interval = {interval_time:.3f}s, "
                    f"max|u| = {max_u:.6f}, "
                    f"max|v| = {max_v:.6f}, "
                    f"error = {total_error:.6e}"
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
                    projection_response,
                    rhie_chow_response,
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
        projection_response,
        rhie_chow_response,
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
    projection_response,
    rhie_chow_response,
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
        # Keep the existing key as the physical projection response for
        # compatibility with saved-result consumers.
        "pressure_response": projection_response,
        "rhie_chow_response": rhie_chow_response,
        "final_timestep": timestep,
        "interrupted": interrupted,
    }
