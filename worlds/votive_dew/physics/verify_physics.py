"""Run directly to regenerate the SI trace and its numerical certificate."""

import json
from math import pi, sqrt
from pathlib import Path

import numpy as np

if __package__:
    from .solver import _simulate
else:
    from solver import _simulate


def _curvature(r, z, b, arc, pressure):
    """Infer both principal curvatures from coordinates, independent of RK4.

    Use centered eighth-order stencils at all interior stencil centers. The
    last four points near each boundary lack a symmetric neighborhood.
    """
    x, y = r[:, ::-1] / b, (z[:, ::-1] - z[:, -1:]) / b
    step = arc / b / (x.shape[1] - 1)
    moments = np.arange(-4.0, 5.0) ** np.arange(9)[:, None]

    def derivative(values, order):
        weights = np.linalg.solve(moments, np.eye(9)[order] * order)
        return np.lib.stride_tricks.sliding_window_view(values, 9, axis=1) @ weights / step**order

    dx, dy = derivative(x, 1), derivative(y, 1)
    speed = np.hypot(dx, dy)
    meridian = (dx * derivative(y, 2) - dy * derivative(x, 2)) / speed**3
    azimuth = dy / (speed * x[:, 4:-4])
    return abs(meridian + azimuth - 2 + pressure * b * b * y[:, 4:-4]).max(), abs(speed - 1).max()


def _disk_volume(r, z, join):
    """Integrate -pi*r² dz on independent degree-eight interpolants.

    Split at the fillet and pressure-surface joins. Twelve Gauss nodes
    integrate each polynomial product exactly (degree <= 23).
    """
    t, w = np.polynomial.legendre.leggauss(12)
    basis = np.linalg.inv(np.vander(np.linspace(-1.0, 1.0, 9), increasing=True))
    value = np.vander(t, 9, increasing=True) @ basis
    deriv = np.vander(t, 8, increasing=True) @ (np.arange(1, 9)[:, None] * basis[1:])
    total = np.zeros(len(r))
    for lo, hi in [(0, join // 2), (join // 2, join), (join, r.shape[1] - 1)]:
        idx = np.arange(lo, hi, 8)[:, None] + np.arange(9)
        radius = r[:, idx] @ value.T
        dz = z[:, idx] @ deriv.T
        total -= pi * ((radius**2 * dz) @ w).sum(1)
    return total


def certify(trace, fine):
    checks = {}

    def check(name, value, comparison, threshold):
        ok = {
            "<": value < threshold,
            ">": value > threshold,
            ">=": value >= threshold,
            "==": value == threshold,
        }[comparison]
        checks[name] = dict(
            value=float(value), comparison=comparison, threshold=float(threshold), passed=bool(ok)
        )

    p, summary = trace["params"], trace["summary"]
    R, g, rho, sigma = (p[k] for k in ("drop_radius", "g", "rho", "sigma"))
    volume = 4 * pi / 3 * R**3
    tau = sqrt(rho * R**3 / sigma)
    dt = 1 / (p["time_scale"] * p["fps"] * p["substeps_per_frame"])
    t = np.array([f["t_phys_s"] for f in fine])
    drops = [f["droplet"] for f in fine]
    leaves = [f["leaf"] for f in fine]
    k = summary["detach_substep"]
    pre, post = drops[:k], drops[k:]
    fall = t[k:] - summary["t_detach_phys_s"]
    check("sample_count", len(t), "==", p["n_frames"] * p["substeps_per_frame"])
    check("film_samples", len(trace["frames"]), "==", p["n_frames"])
    check(
        "time_error_s",
        max(
            abs(t - np.arange(len(t)) * dt).max(),
            max(abs(f["t_film_s"] - p["time_scale"] * f["t_phys_s"]) for f in fine),
        ),
        "<",
        1e-14,
    )
    check(
        "frame_decimation_errors",
        sum(f != fine[i * p["substeps_per_frame"]] for i, f in enumerate(trace["frames"])),
        "==",
        0,
    )
    check(
        "phase_errors",
        sum(
            d["attached"] != (i < k)
            or f["residual_bead"]["active"] != (i >= k)
            or any(a["active"] != (i >= k) for a in f["satellites"])
            for i, (d, f) in enumerate(zip(drops, fine))
        ),
        "==",
        0,
    )
    try:
        json.dumps([trace, fine], allow_nan=False)
        finite = True
    except ValueError:
        finite = False
    check("finite", finite, "==", 1)

    def array(states, key):
        return np.asarray([s[key] for s in states])

    # Load crossing is evaluated on the still-loaded side of the jump.
    tip_acc = array(leaves, "tip_acc_mps2")[:, 2]
    bond = (g + tip_acc) * rho * R**2 / sigma
    critical = (
        2 * pi * p["pin_radius_m"] * sigma * p["pin_efficiency"] / (rho * volume) * rho * R**2 / sigma
    )
    before = summary["loaded_acc_at_release_mps2"]
    release_bond = (g + before) * rho * R**2 / sigma
    check("effective_bond_error", abs(bond - array(drops, "bond_eff")).max(), "<", 1e-12)
    check("largest_prior_bond", bond[:k].max(), "<", critical)
    check("rupture_bond", release_bond, ">=", critical)
    neck = array(drops, "neck_radius_m")
    check("minimum_attached_neck_m", neck[:k].min(), ">", 0)
    check("largest_neck_increase_m", np.diff(neck).max(), "<", 1e-15)
    check("ruptured_neck_m", abs(neck[k:]).max(), "==", 0)
    remaining = t[k] - t[:k]
    asymptotic = remaining < 3.2 * tau
    similarity = neck[:k][asymptotic] / remaining[asymptotic] ** (2 / 3)
    check("similarity_samples", len(similarity), ">=", 11 * p["substeps_per_frame"])
    check("neck_length_gain_m", pre[-1]["neck_length_m"] - pre[0]["neck_length_m"], ">", 0.001)
    check("neck_similarity_relative_spread", np.ptp(similarity) / similarity.mean(), "<", 1e-10)
    m, water = p["modal_mass_kg"], rho * volume
    expected = (m + 2 * water) * (g + before) / (m + 2 * water * p["fractions"][1]) - g
    check("unloading_jump_error_mps2", abs(tip_acc[k] - expected), "<", 1e-10)
    check("upward_acceleration_mps2", min(tip_acc[k : k + 2]), ">", 0)
    check(
        "clamp_displacement_m", np.abs([leaf["centerline_xyz"][0] for leaf in leaves]).max(), "<", 1e-14
    )
    z_tip = array(leaves, "tip_pos_m")[:, 2]
    check("tip_deflection_m", abs(array(leaves, "modal_q").sum(1)).max(), ">=", 0.0015)
    check("upward_recoil_m", z_tip[k:].max() - z_tip[k], ">=", 0.00025)

    r, z = array(pre, "profile_r_m"), array(pre, "profile_z_rel_m")
    join = pre[0]["bulb_start_index"]
    b, arc = array(pre, "pole_radius_m")[:, None], array(pre, "bulb_arc_m")[:, None]
    residual, speed = _curvature(r[:, join:], z[:, join:], b, arc, bond[:k, None] / R**2)
    check("young_laplace_dimensionless", residual, "<", 1e-6)
    check("arc_speed_error", speed, "<", 1e-6)
    check("attached_volume_relative", abs(array(pre, "volume_m3") / volume - 1).max(), "<", 1e-10)
    check("profile_integral_relative", abs(_disk_volume(r, z, join) / volume - 1).max(), "<", 1e-10)
    trapezoid = -pi / 2 * (np.diff(z, axis=1) * (r[:, :-1] ** 2 + r[:, 1:] ** 2)).sum(1)
    check("profile_trapezoid_relative", abs(trapezoid / volume - 1).max(), "<", 1e-4)
    check("profile_min_depth_step_m", np.diff(-z, axis=1).min(), ">", 0)
    check("profile_waist_error_m", abs(r[:, join // 2] - neck[:k]).max(), "<", 1e-13)
    # Minimize vertical clearance over every azimuth. The same tilted pad
    # and smooth fillet are used by Blender. Its closed disk is coplanar.
    grad = array(drops, "contact_gradient")
    anchor = array(drops, "anchor_xyz_m")
    q = np.clip(-z / array(pre, "neck_length_m")[:, None], 0, 1)
    clearance = -z - np.linalg.norm(grad[:k], axis=1)[:, None] * r * q * q * (3 - 2 * q)
    check("attached_clearance_m", clearance.min(), ">=", -1e-6)
    check("contact_gap_m", abs(z[:, 0]).max(), "<", 1e-12)
    check(
        "contact_anchor_error_m",
        max(
            abs(
                np.interp(d["s_contact"], leaf["s_grid"], np.array(leaf["centerline_xyz"])[:, 2])
                - 0.00016
                - d["anchor_xyz_m"][2]
            )
            for d, leaf in zip(drops, leaves)
        ),
        "<",
        1e-10,
    )

    # Independent spherical integration of all three free surfaces.
    c, w = np.polynomial.legendre.leggauss(18)
    p2, p3 = (3 * c**2 - 1) / 2, (5 * c**3 - 3 * c) / 2
    residuals = [f["residual_bead"] for f in fine[k:]]
    h, base = array(residuals, "height_m"), array(residuals, "base_radius_m")
    cap_volume = pi * h * (3 * base**2 + h * h) / 6
    check("residual_contact_m", np.abs(array(residuals, "anchor_xyz_m") - anchor[k:]).max(), "<", 1e-12)
    check("residual_min_height_m", h.min(), ">", 0)
    check("residual_min_base_m", base.min(), ">", 0)
    check(
        "residual_volume_relative", abs(cap_volume / (volume * p["fractions"][1]) - 1).max(), "<", 1e-10
    )
    total = cap_volume.copy()
    centers, bounds = [], []
    for j, group in enumerate([post] + [[f["satellites"][i] for f in fine[k:]] for i in range(2)]):
        name = ["hero", "sat0", "sat1"][j]
        radius = array(group, "radius_m" if j else "eq_radius_m")
        a2 = array(group, "mode_a2")
        a3 = np.zeros_like(a2) if j else array(group, "mode_a3")
        norm = array(group, "radius_norm_m")
        radii = norm[:, None] * (1 + a2[:, None] * p2 + a3[:, None] * p3)
        actual = 2 * pi / 3 * (radii**3 @ w)
        total += actual
        check(name + "_volume_relative", abs(actual / (4 * pi / 3 * radius**3) - 1).max(), "<", 1e-10)
        if not j:
            check(
                "declared_hero_volume_relative",
                abs(actual / array(post, "volume_m3") - 1).max(),
                "<",
                1e-10,
            )
            # |P_l| <= 1 proves positivity between quadrature nodes too.
            check("minimum_radius_over_R0", min(norm * (1 - abs(a2) - abs(a3))) / R, ">", 0.55)
            check("peak_quadrupole", max(abs(a2)), ">=", 0.10)
            for degree, a, factor, visc in [(2, a2, 8, 5), (3, a3, 24, 14)]:
                omega = np.sqrt(factor * sigma / (rho * radius**3))
                gamma = visc * p["mu"] / (rho * radius**2)
                analytic = p[f"initial_a{degree}"] * np.exp(-gamma * fall) * np.cos(omega * fall)
                check(f"a{degree}_analytic_error", abs(a - analytic).max(), "<", 1e-6)
        v, acc = array(group, "vel_mps"), array(group, "acc_mps2")
        speed = np.linalg.norm(v, axis=1)
        re = 2 * p["air_density"] * radius * speed / p["air_viscosity"]
        cd = 24 / re * (1 + 0.15 * re**0.687)
        drag = -0.5 * p["air_density"] * cd * pi * radius**2 * speed
        prediction = (drag / (rho * actual))[:, None] * v
        prediction[:, 2] -= g
        check(name + "_newton_error_mps2", abs(acc - prediction).max(), "<", 1e-8)
        pos = array(group, "com_xyz_m")
        check(
            name + "_velocity_integral_mps",
            abs(np.diff(v, axis=0) - dt * (acc[:-1] + acc[1:]) / 2).max(),
            "<",
            1e-8,
        )
        check(
            name + "_position_integral_m",
            abs(np.diff(pos, axis=0) - dt * (v[:-1] + v[1:]) / 2).max(),
            "<",
            1e-9,
        )
        centers.append(pos)
        bound = norm * (1 + abs(a2) + abs(a3))
        if not j:
            bound += abs(array(post, "centroid_shift_m"))
        bounds.append(bound)
        normal = np.column_stack((-grad[k:], np.ones(len(pos))))
        gap = ((anchor[k:] - pos) * normal).sum(1) / np.linalg.norm(normal, axis=1) - bound
        check(name + "_detached_clearance_m", gap.min(), ">", 0)
        check(name + "_residual_clearance_m", (gap - h).min(), ">", 0)
        check(name + "_flight_jerk_mps3", abs(np.diff(acc, axis=0)).max() / dt, "<", 100.0)
    check("volume_partition_relative", abs(total / volume - 1).max(), "<", 1e-12)
    check("satellite_trail_m", min(np.min(c[:, 2] - centers[0][:, 2]) for c in centers[1:]), ">", 0)
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        separation = np.linalg.norm(centers[a] - centers[b], axis=1)
        check(f"free_surface_gap_{a}_{b}_m", min(separation - bounds[a] - bounds[b]), ">", 0)
    check("satellite_separation_m", separation.max(), ">=", 0.002)
    descent = centers[0][0, 2] - centers[0][-1, 2]
    check("hero_descent_m", descent, ">=", 0.035)
    check("hero_descent_upper_limit_m", descent, "<", 0.065)
    # Bound adjacent accelerations within each phase. Resolve the singular
    # neck separately from regular motion over the final 1 ms before pinch.
    check(
        "leaf_jerk_mps3", max(abs(np.diff(a)).max() for a in [tip_acc[:k], tip_acc[k:]]) / dt, "<", 3000
    )
    jerk = np.linalg.norm(np.diff(array(pre, "acc_mps2"), axis=0), axis=1) / dt
    check("pendant_jerk_mps3", jerk[: -round(0.001 / dt)].max(), "<", 10 * R / tau**3)
    check("terminal_neck_jerk_mps3", jerk.max(), "<", 150 * R / tau**3)
    return dict(
        all_passed=all(c["passed"] for c in checks.values()),
        summary=summary,
        fine_substeps=trace["fine_substeps"],
        checks=checks,
    )


def main():
    trace, fine = _simulate()
    cert = certify(trace, fine)
    directory = Path(__file__).resolve().parent
    for name, data, indent in [("physics_trace", trace, None), ("physics_cert", cert, 2)]:
        (directory / f"{name}.json").write_text(json.dumps(data, allow_nan=False, indent=indent) + "\n")
    print(json.dumps(cert["summary"], indent=2))
    for name, result in cert["checks"].items():
        if not result["passed"]:
            print("FAIL", name, result)
    print(f"{len(cert['checks'])} checks, all_passed: {json.dumps(cert['all_passed'])}")
    return int(not cert["all_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
