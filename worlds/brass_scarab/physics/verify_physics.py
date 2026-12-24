"""Regenerate the SI trace and certify both the walk and its low-friction control."""
# ruff: noqa: E402 -- bootstrap the checkout in the standalone interpreter.

import json
import operator
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.dont_write_bytecode = True
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from worlds.brass_scarab.physics.solver import (
    HEIGHT,
    LAUNCH,
    PERIOD,
    SCENE_SCALE,
    CONTACT_TOL,
    TRIPOD,
    _Tree,
    _exp,
    _simulate,
    _stances,
    build_scarab_rig_si,
    terrain_height,
)


def _encode(trace):
    return json.dumps(trace, allow_nan=False, separators=(",", ":")) + "\n"


def _equations(fine, mu, check):
    action = fine["act"]
    check("max_root_force_n", np.linalg.norm(action[:, :3], axis=1).max(), "==", 0)
    check("max_root_torque_nm", np.linalg.norm(action[:, 3:6], axis=1).max(), "==", 0)
    check("max_joint_torque_nm", abs(action[:, 6:]).max(), "<=", 0.035)
    check("max_eom_residual", abs(fine["balance"]).max(), "<", 1e-10)
    check("max_linear_momentum_error_ns", np.linalg.norm(fine["linear"], axis=1).max(), "<", 1e-10)
    check("max_angular_momentum_error_nms", np.linalg.norm(fine["angular"], axis=1).max(), "<", 1e-10)
    impulse = fine["impulse"]
    n = impulse[:, :, 0]
    excess = np.linalg.norm(impulse[:, :, 1:], axis=2) - mu * n
    check("min_normal_impulse_ns", n.min(), ">=", 0)
    check("max_cone_excess_ns", excess.max(), "<", 1e-10)
    check("max_loaded_gap_m", fine["gap"][n > 0].max(), "<=", CONTACT_TOL)
    check("phantom_force_n", abs(fine["force"][fine["gap"] > 1e-4]).max(initial=0), "==", 0)
    check("normal_complementarity_j", abs(n * fine["speed"][:, :, 0]).max(), "<", 1e-10)
    check("min_foot_clearance_m", min(fine["gap"].min(), fine["final_gap"].min()), ">=", -5e-5)


def _articulation(fine, check):
    model = fine["model"]
    check("rigid_links", len(model.properties), "==", 19)
    check("body_mass_error_kg", abs(model.m[0] - 0.030), "<", 0.001)
    check("total_mass_error_kg", abs(model.mass - 0.042), "<", 0.001)
    check("body_length_error_m", abs(np.ptp(build_scarab_rig_si()[0].vertices[:, 0]) - 0.078), "<", 0.002)
    check("min_volume_m3", min(m.volume for m in model.properties), ">", 0)
    check("min_inertia_kg_m2", np.linalg.eigvalsh(model.I).min(), ">", 0)
    # Cross-check the composite inertia against the link kinetic energy
    # quadratic form in a nontrivial pose for every film frame.
    errors, bias_errors = [], []
    for k in range(0, len(fine["R"]), 20):
        tree = _Tree(model, fine["R"][k], fine["q"][k])
        velocity, omega = np.array([tree.motion(v)[1:] for v in np.eye(24)]).transpose(1, 0, 2, 3)
        gram = np.einsum("aji,bji,j->ab", velocity, velocity, model.m)
        gram += np.einsum("aji,jil,bjl->ab", omega, tree.I, omega)
        errors.append(abs(tree.M - gram).max())
        np.linalg.cholesky(tree.M)

        # Independently differentiate physical link velocities along a
        # constant-rate trajectory. Project Newton and Euler forces by
        # virtual work, bypassing both recursive sweeps of the bias routine.
        v = fine["v"][k]

        def rates(h):
            attitude = _exp(h * v[3:6]) @ fine["R"][k]
            moved = _Tree(model, attitude, fine["q"][k] + h * v[6:])
            return np.array(moved.motion(v)[1:])

        h = 1e-6
        acc, alpha = (rates(h) - rates(-h)) / (2 * h)
        w = tree.motion(v)[2]
        force = model.m[:, None] * (acc + [0.0, 0.0, 9.81])
        torque = np.einsum("ijk,ik->ij", tree.I, alpha) + np.cross(w, np.einsum("ijk,ik->ij", tree.I, w))
        bias = np.einsum("ijk,jk->i", velocity, force) + np.einsum("ijk,jk->i", omega, torque)
        bias_errors.append(abs(tree.bias(v, 9.81)[0] - bias).max())
    check("rnea_vs_differentiated_motion", max(bias_errors), "<", 1e-10)
    check("crba_vs_kinetic_energy", max(errors), "<", 1e-13)


def _gait(trace, fine, check):
    loaded = fine["normal"] > 0.02
    tips = fine["tip"]
    n = trace["params"]["substeps_per_frame"]
    last = len(tips) - n
    check("initial_rest_mps", abs(fine["v"][0]).max(), "==", 0.0)
    check("initial_loaded_feet", loaded[0].sum(), "==", 6)
    check("initial_terrace_m", terrain_height(*tips[0, :, :2].T).max(), "<", 1e-6)
    check("start_com_error_m", abs(fine["com"][0, 0] + 0.042), "<", 0.003)
    check("final_com_x_m", fine["com"][last, 0], ">=", 0.068)
    check("travel_m", fine["com"][last, 0] - fine["com"][0, 0], ">=", 0.11)
    check("min_frame_advance_m", np.diff(fine["com"][::n, 0]).min(), ">=", -1e-12)
    body_com = fine["pos"] + fine["R"] @ fine["model"].local[0]
    check("climb_error_m", abs(body_com[last, 2] - body_com[0, 2] - HEIGHT), "<=", 0.0005)
    check("final_terrace_min_m", terrain_height(*tips[last, :, :2].T).min(), ">=", 0.0058)
    check("final_loaded_feet", loaded[last].sum(), "==", 6)
    upper = (terrain_height(tips[:, :, 0], tips[:, :, 1]) >= 0.0058) & loaded
    check("all_planted_upper_before_f71", upper[:last].all(1).any(), "==", True)
    slip, path = _stances(fine)
    check("max_stance_slip_m", slip.max(), "<", 5e-4)
    check("max_loaded_pad_path_m", path.max(), "<", 5e-4)
    transfers, clearance, sampled = [], [], []
    for j in range(11):
        a, b = [round((LAUNCH + (j + u) * PERIOD) / fine["dt"]) for u in (0, 1)]
        moved = TRIPOD == j % 2
        clearance.extend(fine["gap"][a:b, moved].max(0))
        sampled.extend(fine["gap"][a:b:n, moved].max(0))
        # Require actual single-tripod load, clearance and subsequent landing.
        held = (loaded[a:b] == ~moved).all(1) & (fine["gap"][a:b, moved] > 0.006).all(1)
        if held.sum() * fine["dt"] > 0.04 and loaded[b, moved].all():
            transfers.append(j % 2)
    check("alternating_landed_tripods", len(transfers), ">=", 3)
    check(
        "missed_or_repeated_tripods",
        int(np.count_nonzero(np.diff(transfers) == 0)) + 11 - len(transfers),
        "==",
        0,
    )
    check("min_swing_peak_m", min(clearance), ">=", 0.010)
    check("min_film_swing_peak_m", min(sampled), ">=", 0.010)
    check("peak_pitch_deg", trace["summary"]["peak_pitch_deg"], ">=", 4.0)
    check("passive_tip_motion_m", trace["summary"]["max_antenna_deflection_m"], ">=", 0.001)
    check(
        "phases",
        list(dict.fromkeys(f["phase"] for f in trace["frames"])),
        "==",
        ["lower_stride", "step_ascent", "upper_stride"],
    )


def certify(trace, fine, elapsed):
    checks = {}
    compare = {"==": operator.eq, "<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge}

    def check(name, value, op, threshold):
        if isinstance(value, np.generic):
            value = value.item()
        checks[name] = dict(
            value=value, op=op, threshold=threshold, passed=bool(compare[op](value, threshold))
        )

    p = trace["params"]
    for key, value in dict(
        fps=24, n_frames=72, g=9.81, time_scale=1.0, h_step=0.006, mu=0.65, tau_max=0.035
    ).items():
        check(key, p[key], "==", value)
    check("solve_within_15_s", elapsed <= 15.0, "==", True)
    check("scene_scale", SCENE_SCALE, "==", 100.0)
    check("terrain_rise_m", terrain_height(0.032, 0.0) - terrain_height(0.020, 0.0), "==", 0.006)
    total = len(fine["act"])
    check("substeps", total, ">=", 1440)
    check("dt_sub_s", fine["dt"], "<=", 1 / 480)
    check("duration_phys_s", fine["dt"] * total, "==", 3.0)
    _articulation(fine, check)
    _equations(fine, p["mu"], check)
    _gait(trace, fine, check)
    check("frames", len(trace["frames"]), "==", 72)
    check("trace_bytes", len(_encode(trace).encode()), "<", 2500000)

    ice, other = _simulate(p | dict(mu=0.02))
    _equations(other, 0.02, lambda name, *args: check("ice_" + name, *args))
    base, control = trace["summary"], ice["summary"]
    ratio = abs(control["travel_m"]) / base["travel_m"]
    slip = control["mean_stance_slip_m"] / base["mean_stance_slip_m"]
    check("ice_travel_ratio", ratio, "<", 0.15)
    check("ice_peak_advance_ratio", control["peak_advance_m"] / base["travel_m"], "<", 0.15)
    check("ice_slip_ratio", slip, ">", 10.0)
    summary = base | dict(tripod_transfers=checks["alternating_landed_tripods"]["value"])
    return dict(
        all_passed=all(c["passed"] for c in checks.values()),
        summary=summary,
        ablation=control | dict(travel_ratio=ratio, slip_ratio=slip),
        fine_substeps=total,
        checks=checks,
    )


def main():
    start = perf_counter()
    trace, fine = _simulate()
    elapsed = perf_counter() - start
    cert = certify(trace, fine, elapsed)
    folder = Path(__file__).resolve().parent
    (folder / "physics_trace.json").write_text(_encode(trace))
    (folder / "physics_cert.json").write_text(json.dumps(cert, indent=2, allow_nan=False) + "\n")
    print(f"Solve {elapsed:.3f} s, including certification and ice {perf_counter() - start:.3f} s")
    print(json.dumps(cert["summary"], indent=2))
    control = cert["ablation"]
    print(
        f"Ice travel {control['travel_m'] * 1000:.3f} mm ({control['travel_ratio']:.2%}), slip {control['slip_ratio']:.2f}×"
    )
    for name, c in cert["checks"].items():
        if not c["passed"]:
            print("FAIL", name, c)
    print(f"{len(cert['checks'])} checks, all_passed: {json.dumps(cert['all_passed'])}")
    return int(not cert["all_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
