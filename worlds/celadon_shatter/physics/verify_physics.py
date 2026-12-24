"""Regenerate Study 03, checking the unrounded solve and a slow launch."""

import json
import operator
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.dont_write_bytecode = True
if __package__:
    from .solver import SCENE_SCALE, _simulate
else:
    from solver import SCENE_SCALE, _simulate


def _encode(trace):
    return json.dumps(trace, allow_nan=False, separators=(",", ":")) + "\n"


def _partition(bowl, rho, check):
    """Audit both the cut surfaces and the intervening solid.

    Split every mapped triangular prism into three tetrahedra using exactly
    the sweep diagonals used for the walls. All must preserve orientation.
    The independent uncut volume also catches a missing or duplicated cell.
    """
    shards = bowl.shards
    n = len(bowl.skin)
    face = np.sort(bowl.triangles, axis=1)
    domain = bowl.skin[face, :2]
    det = np.linalg.det(domain[:, 1:] - domain[:, :1])
    a, b, c = bowl.skin[face, 2:5].transpose(1, 0, 2)
    x, y, z = bowl.skin[face, 5:8].transpose(1, 0, 2)
    six_v = np.stack(
        [
            np.einsum("ij,ij->i", np.cross(u, v), w)
            for u, v, w in [(b - a, c - a, z - a), (b - a, z - a, y - a), (y - x, z - x, x - a)]
        ]
    )
    volumes = six_v * np.sign(det) / 6
    check("min_oriented_tetrahedron_m3", volumes.min(), ">", 0)
    check("tetrahedral_fill_relative_error", abs(volumes.sum() / bowl.intact_volume - 1), "<", 1e-12)
    check("partition_relative_error", abs(sum(s.volume for s in shards) / bowl.intact_volume - 1), "<", 1e-12)
    check(
        "mass_partition_relative_error",
        abs(sum(s.mass for s in shards) / (rho * bowl.intact_volume) - 1),
        "<",
        1e-12,
    )
    check("min_volume_m3", min(s.volume for s in shards), ">", 0)
    check("min_inertia_eigenvalue_kg_m2", np.linalg.eigvalsh([s.inertia for s in shards]).min(), ">", 0)
    check("min_bond_area_m2", min(b.area_m2 for b in bowl.bonds), ">", 0)
    check("max_bond_unit_error", max(abs(np.linalg.norm(b.normal) - 1) for b in bowl.bonds), "<", 1e-12)
    check("base_z_m", min(s.vertices[:, 2].min() for s in shards), "==", 0)
    check("rim_z_m", max(s.vertices[:, 2].max() for s in shards), "==", 0.092)
    check("n_shards", len(shards), "==", 42)

    def unmatched(tris):
        edges = np.concatenate([tris[:, [i, (i + 1) % 3]] for i in range(3)])
        keys = edges[:, 0] * (2 * n) + edges[:, 1]
        reverse = edges[:, 1] * (2 * n) + edges[:, 0]
        return len(edges) - len(np.intersect1d(keys, reverse))

    check("nonmanifold_or_reversed_edges", sum(unmatched(s.faces) for s in shards), "==", 0)
    exterior = np.vstack([s.vertex_ids[s.faces[s.slots == 0]] for s in shards])
    check("unmatched_exterior_half_edges", unmatched(exterior), "==", 0)
    cuts = np.vstack([s.vertex_ids[s.faces[s.slots == 1]] for s in shards])
    left = {tuple(t) for t in cuts}
    check(
        "unpaired_fracture_faces",
        len(cuts) - len(left.intersection(tuple(t) for t in cuts[:, ::-1])),
        "==",
        0,
    )


def _floor(fine):
    """Reconstruct actual world-space vertex minima at *every* accepted state."""
    low = np.full(len(fine["x"]), np.inf)
    for i, s in enumerate(fine["bowl"].shards):
        w, x, y, z = fine["q"][:, i].T
        vertical = np.column_stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))
        levels = vertical @ (s.vertices - s.com).T
        low = np.minimum(low, levels.min(1) + fine["x"][:, i, 2])
    return low


def _seams_and_chips(trace, fine, check):
    """Transport interface centroids independently with both incident poses."""
    wave = fine["wave"]
    rest = np.stack([s.com for s in fine["bowl"].shards])

    def centroids(index):
        q = fine["q"][:, index]
        axis = q[:, :, 1:]
        local = wave.center - rest[index]
        rotated = local + 2 * np.cross(axis, np.cross(axis, local) + q[:, :, :1] * local)
        return fine["x"][:, index] + rotated

    left, right = map(centroids, wave.edges.T)
    intact = np.arange(len(left))[:, None] <= wave.broken
    check("max_intact_seam_opening_m", np.linalg.norm((left - right)[intact], axis=1).max(), "<", 1e-12)
    chips = fine["chips"]
    origins = trace["splinter_bonds"]
    onset = np.isfinite(chips[:, :, 0]).argmax(0)
    check("splinter_onset_errors", np.count_nonzero(onset != wave.broken[origins]), "==", 0)
    emitted = chips[onset, np.arange(len(onset))]
    check("splinter_source_error_m", np.linalg.norm(emitted - left[onset, origins], axis=1).max(), "<", 1e-12)
    # Eliminate launch velocity from the linear-drag solution using two
    # successive displacements. Exclude intervals crossing the floor.
    drag = trace["params"]["drag_per_s"]
    decay = np.exp(-drag * fine["dt"])
    terminal = np.array([0, 0, -trace["params"]["g"] / drag])
    dx = np.diff(chips, axis=0)
    free = chips[:, :, 2] > 0.0004
    airborne = free[:-2] & free[1:-1] & free[2:]
    error = dx[1:] - decay * dx[:-1] - (1 - decay) * fine["dt"] * terminal
    check("splinter_ballistic_residual_m", np.linalg.norm(error[airborne], axis=1).max(), "<", 1e-12)
    margin = np.minimum(chips[:, :, :2] - [-0.65, -0.55], [0.95, 0.55] - chips[:, :, :2])
    check("splinter_plinth_margin_m", np.nanmin(margin), ">", 0.0025)


def _ablation(p, check):
    trace, fine = _simulate(p, v_scale=0.25)
    x = fine["x"][:, :-1]
    i, j = np.triu_indices(x.shape[1], 1)
    length = np.linalg.norm(x[:, i] - x[:, j], axis=2)
    error = abs(length - length[0]).max()
    strikes = [
        (k, c, idx)
        for k, c in fine["records"]
        for idx in np.flatnonzero(c["ball"] & ~c["floor"] & (c["normal"] > 0))
    ]
    check("control_sphere_contacts", len(strikes), ">", 0)
    check("control_broken_bonds", trace["summary"]["broken_bonds"], "==", 0)
    check("control_max_pair_separation_change_m", error, "<", 1e-9)
    check("control_peak_pa", fine["wave"].peak.max(), "<", p["sigma_crit_pa"])
    check("control_rigid_components", fine["owner"].max() + 1, "==", 1)
    if strikes:
        step, c, idx = strikes[0]
        check("control_approach_normal_mps", c["vel"][idx, 0], "<", 0)
        check("control_rebound_normal_mps", c["speed_after"][idx], ">", 0)
        # A mobile target can recede faster than the ball. Measure rebound
        # in their common contact frame and verify a real interval of flight.
        nxt = strikes[1][0] if len(strikes) > 1 else len(x)
        check("control_unloaded_steps_after_rebound", nxt - step - 1, ">", 1)
    check("control_chips", trace["summary"]["splinters"], "==", 0)


def certify(trace, fine):
    checks = {}

    def check(name, value, op, threshold):
        if isinstance(value, np.generic):
            value = value.item()
        compare = {
            "==": operator.eq,
            "<": operator.lt,
            ">": operator.gt,
            ">=": operator.ge,
            "<=": operator.le,
        }
        checks[name] = dict(
            value=value, op=op, threshold=threshold, passed=bool(compare[op](value, threshold))
        )

    p, summary = trace["params"], trace["summary"]
    x, v, q, dt = (fine[k] for k in ("x", "v", "q", "dt"))
    total = len(x) - 1
    check("scene_scale", SCENE_SCALE, "==", 10.0)
    for key, value in dict(
        g=9.81,
        time_scale=5.0,
        fps=24,
        n_frames=72,
        substeps_per_frame=20,
        rho_ceramic=2400.0,
        rho_brass=8500.0,
        sphere_radius_m=0.024,
        mu_slate=0.52,
        mu_shard=0.45,
        e_ceramic=0.28,
        e_brass=0.34,
    ).items():
        check(key, p[key], "==", value)
    check("fine_substeps", total, "==", 1440)
    check("duration_phys_s", summary["duration_phys_s"], "==", 0.60)
    check("duration_error_s", abs(total * dt - 0.6), "<", 1e-15)
    check(
        "sphere_mass_error_kg", abs(summary["sphere_mass_kg"] - 4 * np.pi * 0.024**3 * 8500 / 3), "<", 1e-14
    )
    _partition(fine["bowl"], p["rho_ceramic"], check)
    records = [c for _, c in fine["records"]]
    hit = next(k for k, c in fine["records"] if (c["ball"] & ~c["floor"] & (c["normal"] > 0)).any())
    check("impact_frame_lower", summary["impact_frame"], ">=", 12)
    check("impact_frame_upper", summary["impact_frame"], "<=", 17)
    check("preimpact_drift_m", np.linalg.norm(x[:hit, :-1] - x[0, :-1], axis=2).max(), "<", 1e-12)
    check("preimpact_rotation", abs(q[:hit, :-1] - q[0, :-1]).max(), "<", 1e-12)
    gravity = np.array([0, 0, -p["g"]])
    times = dt * np.arange(hit)[:, None]
    expected = p["start_m"] + times * p["launch_mps"] + 0.5 * times**2 * gravity
    check("ballistic_position_error_m", abs(x[:hit, -1] - expected).max(), "<", 1e-12)
    check(
        "ballistic_acceleration_error_mps2",
        abs(np.diff(v[:hit, -1], axis=0) / dt - gravity).max(),
        "<",
        1e-12,
    )
    check("quaternion_norm_error", abs(np.linalg.norm(q, axis=2) - 1).max(), "<", 1e-12)
    lin, torque, gyro = fine["residual"].T
    check("newton_residual_n", lin.max(), "<", 1e-10)
    check("euler_residual_nm", (torque + gyro).max(), "<", 1e-10)
    check("action_reaction_ns", max(c["pair"] for c in records), "<", 1e-11)
    check("split_events", len(fine["splits"]), ">", 0)
    check("fracture_linear_error_ns", max(e[1] for e in fine["splits"]), "<", 1e-11)
    check("fracture_angular_error_nms", max(e[2] for e in fine["splits"]), "<", 1e-11)
    wave = fine["wave"]
    check("fracture_energy_error_j", max(e[4] for e in fine["splits"]), "<", 1e-11)
    check("released_energy_j", wave.spent, "<=", float(wave.available))
    check("min_normal_impulse_ns", min(c["normal"].min() for c in records), ">=", 0)
    check("max_cone_excess_ns", max((c["tangent"] - c["mu"] * c["normal"]).max() for c in records), "<", 1e-9)
    phantom = max(np.linalg.norm(c["impulse"][c["gap"] > 1e-3], axis=1).max(initial=0) for c in records)
    check("phantom_force_n", phantom / dt, "==", 0)
    check("max_contact_delta_energy_j", max(c["energy"] for c in records), "<=", 1e-9)
    check("min_shard_z_m", _floor(fine).min(), ">=", -5e-4)
    check("min_sphere_z_m", x[:, -1, 2].min() - p["sphere_radius_m"], ">=", -2e-4)
    check("min_splinter_z_m", np.nanmin(fine["chips"][:, :, 2]), ">=", 0.0004)
    check("splinters", summary["splinters"], "==", 80)
    _seams_and_chips(trace, fine, check)
    broken = np.isfinite(wave.broken)
    check("fracture_fraction", broken.mean(), ">=", 0.8)
    check("subcritical_breaks", np.sum(broken & (wave.peak <= p["sigma_crit_pa"])), "==", 0)
    check("wave_start_after_impact", wave.broken.min() - hit, ">=", 0)
    span = np.ptp(wave.broken[broken]) * dt
    check("rupture_span_lower_s", span, ">=", 0.010)
    check("rupture_span_upper_s", span, "<=", 0.035)
    check("first_rupture_x_m", wave.center[wave.broken.argmin(), 0], "<", -0.05)
    check("last_rupture_x_m", wave.center[broken, 0][wave.broken[broken].argmax()], ">", 0.04)
    final = fine["owner"][-1]
    moved = np.linalg.norm(x[-1, :-1] - x[0, :-1], axis=1) > 0.001
    check("distinct_free_moving_shards", np.count_nonzero((np.bincount(final)[final] == 1) & moved), ">=", 32)
    check("debris_radius_m", np.linalg.norm(x[:, :-1, :2], axis=2).max(), ">=", 0.35)
    check("scatter_x_min_m", x[:, :-1, 0].min(), ">=", -0.18)
    check("scatter_x_max_m", x[:, :-1, 0].max(), "<=", 0.55)
    check("scatter_abs_y_max_m", abs(x[:, :-1, 1]).max(), "<=", 0.30)
    check("sphere_delta_vx_mps", v[-1, -1, 0] - v[0, -1, 0], "<=", -0.35)
    check(
        "sphere_slate_rebound_mps",
        max(c["speed_after"][c["ball"] & c["floor"] & (c["normal"] > 0)].max(initial=0) for c in records),
        ">",
        0.05,
    )
    sliding = set()
    airborne = 0
    for k, c in fine["records"]:
        ids = c["ids"][c["floor"] & ~c["ball"] & (c["normal"] > 0) & (c["friction_work"] < -1e-9)]
        sliding.update(ids)
        if k > wave.broken[broken].max():
            airborne += np.sum(~c["floor"] & ~c["ball"] & (c["points"][:, 2] > 0.02) & (c["normal"] > 1e-6))
    check("shards_with_slate_friction", len(sliding), ">=", 18)
    check("midair_shard_contacts", airborne, ">", 0)
    frames = trace["frames"]
    check("film_frames", len(frames), "==", 72)
    phases = list(dict.fromkeys(f["phase"] for f in frames))
    check("phases", phases, "==", ["approach", "fracture_wave", "debris_scatter", "slate_settle"])
    for key, states in (("pos_m", x), ("quat_wxyz", q)):
        sampled = np.array([[obj[key] for obj in [*f["shards"], f["sphere"]]] for f in frames])
        check("trace_error_" + key, abs(sampled - states[: -1 : p["substeps_per_frame"]]).max(), "<", 5.1e-12)
    check("trace_bytes", len(_encode(trace).encode()), "<", 2_500_000)
    _ablation(p, check)
    return dict(
        all_passed=all(c["passed"] for c in checks.values()),
        summary=summary,
        fine_substeps=total,
        checks=checks,
    )


def main():
    start = perf_counter()
    trace, fine = _simulate()
    elapsed = perf_counter() - start
    cert = certify(trace, fine)
    path = Path(__file__).resolve().parent
    (path / "physics_trace.json").write_text(_encode(trace))
    (path / "physics_cert.json").write_text(json.dumps(cert, indent=2, allow_nan=False) + "\n")
    print(f"Solve {elapsed:.3f} s, including certification and control {perf_counter() - start:.3f} s")
    print(json.dumps(cert["summary"], indent=2))
    for name, check in cert["checks"].items():
        if not check["passed"]:
            print("FAIL", name, check)
    print(f"{len(cert['checks'])} checks, all_passed: {json.dumps(cert['all_passed'])}")
    return int(not cert["all_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
