"""Regenerate Study 02's SI trace and audit every node of every time step."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .solver import SCENE_SCALE, _simulate, collider_sdf, wind_field
else:
    from solver import SCENE_SCALE, _simulate, collider_sdf, wind_field


def norm(x):
    return np.linalg.norm(x, axis=-1)


def _air_load(x, velocity, dt, p):
    """Reassemble pressure and drag from the deformed metric and relative flow."""
    u, v = np.gradient(x, axis=(1, 2))
    normal = np.cross(u, v)
    normal /= norm(normal)[..., None]
    times = np.arange(len(x))[:, None, None] * dt
    rel = wind_field(x, times, p) - velocity
    vn = (normal * rel).sum(-1, keepdims=True)
    area = p["length_m"] * p["width_m"] / (p["nu"] * p["nv"])
    return area * p["rho_air"] / 2 * (p["pressure"] * abs(vn) * vn * normal + p["drag_speed_mps"] * rel)


def _contact_span(n, mask):
    """Independently unwrap the normal azimuth along each loaded warp."""
    angle = np.arctan2(n[..., 1], n[..., 0])
    spans = []
    for strand, loaded in zip(angle.T, mask.T):
        if loaded.any():
            spans.append(np.ptp(np.unwrap(strand[loaded])))
    return np.degrees(max(spans, default=0.0))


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

    p, frames = trace["params"], trace["frames"]
    x, v = fine["x"], fine["v"]
    n = len(x) - 1
    steps = p["substeps_per_frame"]
    dt = 1 / (p["fps"] * steps * p["time_scale"])
    samples = np.arange(0, n, steps)
    check("scene_scale", SCENE_SCALE, "==", 1.0)
    check("time_scale", p["time_scale"], "==", 1.0)
    check("fps", p["fps"], "==", 24)
    check("gravity_mps2", p["g"], "==", 9.81)
    check("friction", p["mu_horn"], "==", 0.68)
    check("substeps_per_frame", steps, ">=", 16)
    check("areal_density_kg_m2", p["areal_density"], "==", 0.145)
    check("grid", x.shape[1:] == (42, 10, 3), "==", True)
    check("film_samples", len(frames), "==", 72)
    check("fine_steps", n, ">=", 1152)
    check("duration_s", n * dt, "==", 3.0)
    check("frame_time_error_s", max(abs(f["t"] - i / 24) for i, f in enumerate(frames)), "<", 1e-14)
    finite = all(np.isfinite(array).all() for array in fine.values())
    try:
        json.dumps(trace, allow_nan=False)
    except ValueError:
        finite = False
    check("finite", finite, "==", True)

    # Check every interval, including the 16 following the last shutter.
    mass = p["areal_density"] * 1.65 * 0.28 / 420
    gravity = mass * np.array([0.0, 0.0, -9.81])
    air = _air_load(x[:-1], v[:-1], dt, p)
    internal = fine["internal"][:-1]
    force = fine["contact"][1:]
    acceleration = np.diff(v, axis=0) / dt
    residual = mass * acceleration - (gravity + air + internal + force)
    check("aero_reconstruction_n", norm(air - fine["aero"][:-1]).max(), "<", 1e-12)
    check("momentum_residual_n", norm(residual).max(), "<", 1e-10)
    check("net_internal_force_n", norm(internal.sum((1, 2))).max(), "<", 1e-10)
    check("position_integral_m", norm(np.diff(x, axis=0) - v[1:] * dt).max(), "<", 1e-12)
    check("peak_acceleration_mps2", norm(acceleration).max(), "<", 5000.0)
    check("smallest_free_node_travel_m", norm(x[15 * steps] - x[0]).min(), ">", 0.90)
    for axis, key, rest in [(1, "warp", 1.65 / 41), (2, "weft", 0.28 / 9)]:
        strain = abs(norm(np.diff(x, axis=axis)) / rest - 1)
        check(key + "_max_strain", strain.max(), "<", 0.025)
    check("minimum_hem_to_hem_width_m", norm(x[:, :, 0] - x[:, :, -1]).min(), ">", 0.18)

    # Recompute the final, curved-surface normals, rather than testing the
    # tangent planes used inside the iterative solve.
    distance = np.empty(x.shape[:-1])
    normal = np.empty_like(x)
    owner = np.empty_like(distance, dtype=int)
    for k in range(0, n + 1, 32):
        batch = slice(k, k + 32)
        distance[batch], normal[batch], owner[batch] = collider_sdf(x[batch])
    fn = (normal[1:] * force).sum(-1)
    ft = force - fn[..., None] * normal[1:]
    check("sdf_min_m", distance.min(), ">=", -1e-4)
    check("normal_unit_error", abs(norm(normal) - 1).max(), "<", 1e-10)
    check("normal_force_min_n", fn.min(), ">=", 0.0)
    check("phantom_force_n", norm(force[distance[1:] > 1e-3]).max(), "==", 0.0)
    check("friction_excess_n", (norm(ft) - p["mu_horn"] * fn).max(), "<", 1e-9)
    check("friction_positive_work_w", (ft * v[1:]).sum(-1).max(), "<", 1e-9)
    active = (normal * fine["contact"]).sum(-1) > 0
    check("loaded_gap_m", abs(distance[active]).max(initial=0), "<", 1e-3)
    check("launch_clearance_m", distance[0].min(), ">", 0.15)
    check("launch_contacts", active[0].sum(), "==", 0)
    check("launch_rightmost_x_m", x[0, ..., 0].max(), "<", 0.0)
    horn = active & (owner == 1)
    counts = horn.sum((1, 2))
    first = np.argmax(counts > 0)
    check("impact_frame", first / steps, ">=", 20)
    check("impact_frame_upper", first / steps, "<", 28.01)
    travel = (x[first] - x[0])[..., 0].mean()
    check("approach_travel_m", travel, ">=", 0.90)
    check("approach_report_error_m", abs(travel - trace["summary"]["approach_travel_m"]), "<", 1e-12)
    check("sustained_horn_contacts", counts[36 * steps :].min(), ">=", 10)
    check("minimum_frame_contacts", counts[samples[36:]].min(), ">=", 10)
    height = x[36 * steps :, ..., 2][horn[36 * steps :]]
    median_height = np.median(height) if len(height) else 0.0
    check("median_snag_height_m", median_height, ">=", 0.10)
    check("median_snag_height_upper_m", median_height, "<", 0.34)
    spans = np.array([_contact_span(normal[k], horn[k]) for k in range(first, n + 1)])
    check("max_wrap_angle_deg", spans.max(), ">=", 100.0)
    check("sustained_wrap_deg", spans[36 * steps - first :].min(), ">=", 100.0)
    check("wrap_report_error_deg", abs(spans.max() - trace["summary"]["max_wrap_angle_deg"]), "<", 1e-9)

    # The launch puts the longer limb at u=0. Follow that same hem even
    # during a reversal, so switching endpoints cannot create flutter.
    tip = x[samples[38:], 0].mean(1)
    check("tail_flutter_amp_m", np.ptp(tip[:, 2]), ">=", 0.18)
    check("minimum_tail_x_m", tip[:, 0].min(), ">", 0.65)
    moving = v[38 * steps :, :12, :, 1:]
    energy = 0.5 * mass * (moving**2).sum((1, 2, 3))
    check("minimum_transverse_kinetic_j", energy.min(), ">", 1e-6)
    # A pulse should reach the hem later than the interior of the tail.
    for axis, direction in [(1, "lateral"), (2, "vertical")]:
        motion = x[38 * steps :, :8, :, axis].mean(2)
        motion -= motion.mean(0)
        corr = np.correlate(motion[:, 0], motion[:, 7], "full")
        lag = (corr.argmax() - len(motion) + 1) * dt
        check(direction + "_wave_lag_s", lag, ">", 0.0)
        check(direction + "_wave_lag_upper_s", lag, "<", 0.25)
    scarves = [f["scarf"] for f in frames]
    check(
        "trace_rounding_error_m",
        abs(np.asarray([s["positions"] for s in scarves]) - x[samples]).max(),
        "<",
        5.01e-7,
    )
    check(
        "trace_mask_errors",
        np.count_nonzero(np.asarray([s["contact_mask"] for s in scarves]) != active[samples]),
        "==",
        0,
    )
    check(
        "trace_count_errors",
        sum(s["contact_count"] != active[k].sum() for s, k in zip(scarves, samples)),
        "==",
        0,
    )
    # Ablation: change only the coefficient of friction. A positional
    # attachment or a kinematic path would survive this intervention.
    control, _ = _simulate({**p, "mu_horn": 0.0})
    free_counts = [f["scarf"]["contact_count"] for f in control["frames"]]
    check("frictionless_impact_contacts", max(free_counts), ">", 0)
    check("frictionless_late_contacts", max(free_counts[36:]), "==", 0)
    check("frictionless_final_gap_m", control["frames"][-1]["scarf"]["min_sdf_m"], ">", 0.15)
    return dict(
        all_passed=all(c["passed"] for c in checks.values()),
        summary=trace["summary"],
        fine_substeps=n,
        checks=checks,
    )


def main():
    start = perf_counter()
    trace, fine = _simulate()
    print(f"Solve {perf_counter() - start:.3f} s")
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
