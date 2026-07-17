import numpy as np

from .boundary import apply_pressure_bc, apply_velocity_bc
from .grid import initialize_fields
from .operators import (
    face_divergence,
    interpolate_velocity_faces,
    momentum_predictor,
    project,
    rhie_chow_faces,
    update_pressure,
)
from .poisson import solve_poisson


def run_simulation(config, checkpoint_callback=None):
    """Run the collocated-grid incremental projection algorithm."""
    fields = initialize_fields(config)
    u, v = apply_velocity_bc(fields["u"], fields["v"], config.u_lid)
    p = apply_pressure_bc(fields["p"])
    phi = fields["phi"]
    u_face, v_face = interpolate_velocity_faces(u, v)
    errors = []
    divergences = []
    interrupted = False
    timestep = -1

    try:
        for timestep in range(config.max_timestep):
            old_u = u.copy()
            old_v = v.copy()
            u_star, v_star = momentum_predictor(
                u, v, p, u_face, v_face, config
            )
            apply_velocity_bc(u_star, v_star, config.u_lid)

            u_face_star, v_face_star = rhie_chow_faces(
                u_star, v_star, p, config.dt, config.dx, config.dy
            )
            rhs = face_divergence(
                u_face_star, v_face_star, config.dx, config.dy
            ) / config.dt
            phi = solve_poisson(
                rhs, config.dx, config.dy, config, initial=phi
            )
            u, v, u_face, v_face = project(
                u_star, v_star, u_face_star, v_face_star, phi, config
            )
            apply_velocity_bc(u, v, config.u_lid)
            p = update_pressure(p, phi)

            delta = np.sqrt(
                np.mean((u[1:-1, 1:-1] - old_u[1:-1, 1:-1]) ** 2)
                + np.mean((v[1:-1, 1:-1] - old_v[1:-1, 1:-1]) ** 2)
            )
            div_inf = np.max(np.abs(face_divergence(
                u_face, v_face, config.dx, config.dy
            )[1:-1, 1:-1]))
            errors.append(delta)
            divergences.append(div_inf)

            if not np.isfinite(delta + div_inf + np.max(np.abs(u))):
                raise FloatingPointError(
                    "Non-finite solution detected; reduce dt or refine settings."
                )
            if config.report_interval and timestep % config.report_interval == 0:
                print(
                    f"[step {timestep:7d}] du_rms={delta:.3e} "
                    f"div_inf={div_inf:.3e} max|u|={np.max(np.abs(u)):.5f}"
                )
            if (
                checkpoint_callback is not None
                and config.checkpoint_interval > 0
                and (timestep + 1) % config.checkpoint_interval == 0
            ):
                checkpoint_callback(_result(
                    u, v, p, phi, u_face, v_face, errors,
                    divergences, timestep, False,
                ))
            if timestep > 5 and delta < config.velocity_tolerance:
                break
    except KeyboardInterrupt:
        interrupted = True

    return _result(
        u, v, p, phi, u_face, v_face, errors, divergences,
        timestep, interrupted,
    )


def _result(u, v, p, phi, uf, vf, errors, divergences, step, interrupted):
    return {
        "u": u,
        "v": v,
        "p": p,
        "phi": phi,
        "u_face": uf,
        "v_face": vf,
        "error_history": np.asarray(errors),
        "divergence_history": np.asarray(divergences),
        "final_timestep": step,
        "interrupted": interrupted,
    }
