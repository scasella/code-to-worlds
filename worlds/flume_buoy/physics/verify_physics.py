"""Regenerate the trace, Lagrangian archive and substep certificate."""

# ruff: noqa: E402
from hashlib import sha256
from io import BytesIO
import json
import operator
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.dont_write_bytecode = True
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from worlds.flume_buoy.physics.solver import (
    SCENE_SCALE,
    FLUME_BOUNDS,
    GATE,
    HALF,
    _integrals,
    _simulate,
    _pack,
    buoy_sdf_local,
    rotation,
    sluice_gate_z,
)


def _brute_force(snapshots, n, radius):
    """Check every rebuild. Between rebuilds the triangle inequality
    limits relative displacement to strictly less than the verified skin.
    """
    errors = 0
    for coords, keys in snapshots:
        size = coords.shape[1]
        errors += np.count_nonzero(keys // size >= keys % size)
        got = np.sort(keys)
        expected = []
        for lo in range(0, n, 64):
            hi = min(n, lo + 64)
            x, y, z = coords[:, lo:hi, None] - coords[:, None, lo:]
            u, v = np.nonzero(x * x + y * y + z * z < radius * radius)
            expected.append(((u + lo) * size + v + lo)[u < v])
        expected = np.concatenate(expected)
        if not np.array_equal(got, expected):
            errors += abs(len(got) - len(expected)) + len(np.setxor1d(got, expected)) + 1
    return errors


def _encoded(trace):
    return (json.dumps(trace, allow_nan=False, separators=(",", ":")) + "\n").encode()


def certify(trace, data, fine, snapshots, elapsed):
    checks = {}

    def check(name, value, op, limit):
        if isinstance(value, np.generic):
            value = value.item()
        compare = {
            "==": operator.eq,
            "<": operator.lt,
            ">": operator.gt,
            "<=": operator.le,
            ">=": operator.ge,
        }
        checks[name] = dict(value=value, op=op, threshold=limit, passed=bool(compare[op](value, limit)))

    p, s, frames = trace["params"], trace["summary"], trace["frames"]
    check("scene_scale", SCENE_SCALE, "==", 100.0)
    for key, val in dict(
        g=9.81,
        rho_0=1000.0,
        fps=24,
        n_frames=72,
        time_scale=10.0,
        duration_phys_s=0.30,
        duration_film_s=3.0,
        gamma=7,
        rho_buoy=520.0,
    ).items():
        check(key, p[key], "==", val)
    check("solve_s", elapsed, "<=", 15.0)
    total = len(fine["mean_rho"]) - p["warm_steps"]
    check("substeps", total, ">=", 1440)
    check("cfl", p["c0"] * p["dt_sub_s"] / p["h_sph"], "<=", 0.5)
    check("xsph", p["xsph"], "<=", 0.04)
    check("trace_bytes", len(_encoded(trace)), "<", 1_000_000)
    check("archive_digest", sha256(data).hexdigest(), "==", trace["fluid_particles_sha256"])
    with np.load(BytesIO(data), allow_pickle=False) as z:
        x, v = z["pos"], z["vel"]
        check(
            "archive_payload",
            all(
                z[k].shape == (72, s["n_fluid"]) + shape
                and z[k].dtype == np.float32
                and np.isfinite(z[k]).all()
                for k, shape in [("pos", (3,)), ("vel", (3,)), ("rho", ()), ("vort", ())]
            ),
            "==",
            True,
        )
        check("boundary_samples", len(z["buoy_b_local"]), "==", s["n_boundary"])
        check("boundary_surface_error_m", abs(buoy_sdf_local(z["buoy_b_local"])).max(), "<", 1e-12)
    check("frames", len(frames), "==", 72)
    check(
        "phases",
        [f["phase"] for f in frames if f["frame"] in (0, 4, 23, 53)],
        "==",
        ["hydrostatic_hold", "bore_surge", "buoy_impact_heave", "wall_reflection_righting"],
    )
    check("particle_count", 3200 <= x.shape[1] <= 3800, "==", True)
    check("boundary_count", 350 <= s["n_boundary"] <= 550, "==", True)
    check("rebuilds_compared", len(snapshots), "==", s["rebuilds"])
    check("neighbor_set_errors", _brute_force(snapshots, x.shape[1], 2 * p["h_sph"] + p["skin"]), "==", 0)
    check("max_reused_pair_displacement_bound_m", fine["reuse_bound_m"].max(), "<", p["skin"])
    check("sound_speed_mps", 6.5 <= p["c0"] <= 8.0, "==", True)
    check("kinematic_viscosity", 1.5e-5 <= p["nu"] <= 4e-5, "==", True)
    check("buoy_mass_kg", 0.001 <= trace["buoy"]["mass_kg"] <= 0.0013, "==", True)
    check("positive_inertia", np.linalg.eigvalsh(trace["buoy"]["inertia_kg_m2"]).min(), ">", 0.0)
    check("fluid_mass_rel_drift", np.ptp(fine["mass_kg"]) / fine["mass_kg"][0], "==", 0.0)
    check(
        "finite_at_every_step",
        all(np.isfinite(a).all() for a in fine.values()) and bool(fine["finite"].all()),
        "==",
        True,
    )
    check("mean_interior_density_deviation", fine["bulk_dev"].mean(), "<=", 0.025)
    check("mean_all_particle_density_deviation", fine["mean_abs_dev"].mean(), "<=", 0.025)
    check("max_global_mean_density_deviation", abs(fine["mean_rho"] / p["rho_0"] - 1.0).max(), "<=", 0.02)
    for name in ["ff_n", "fb_n", "fb_nm", "step_error"]:
        check("max_" + name, fine[name].max(), "<", 1e-15 if name == "ff_n" else 1e-12)
    check("free_float_wall_impulse_ns", fine["impulse_ns"].max(), "==", 0.0)
    check("f00_mean_speed_mps", np.linalg.norm(v[0], axis=1).mean(), "<", 0.04)
    check("f00_keel_m", frames[0]["keel_z_m"], ">=", 0.004)
    check("max_pre_wave_acceleration_mps2", max(abs(f["acc_z_mps2"]) for f in frames[:3]), "<", 1.5)
    # Bound the tilted waterline using the maximum horizontal hull radius.
    # Check the entire volume interval against Archimedes, not a height ratio.
    draft = []
    for f in frames[:3]:
        u = rotation(f["quat_wxyz"])[2]
        waterline = (0.015 - f["pos_m"][2]) / u[2]
        tilt = 0.009 * np.linalg.norm(u[:2]) / u[2]
        draft.append([_integrals(waterline + d)[0] / trace["buoy"]["volume_m3"] for d in (-tilt, tilt)])
    check(
        "archimedes_max_relative_error",
        abs(np.array(draft) / (p["rho_buoy"] / p["rho_0"]) - 1).max(),
        "<=",
        0.12,
    )
    check("bore_crest_m", max(f["z_crest_m"] for f in frames[10:35]), ">=", 0.022)
    check("heave_m", s["heave_m"], ">=", 0.009)
    check("surge_m", s["surge_m"], ">=", 0.010)
    check("pitch_liveness_deg", s["peak_pitch_deg"], ">=", 12.0)
    for k in ("peak_pitch_deg", "peak_roll_deg"):
        check(k, s[k], "<", 65.0)
    check("min_wall_clearance_m", fine["clearance_m"].min(), ">=", 0.0005)
    check(
        "gate_lift_error_m",
        max(abs(f["gate_z_m"] - sluice_gate_z(f["frame"] / 240)) for f in frames),
        "<",
        1e-12,
    )
    # Even a sphere enclosing the lantern and hull clears the gate plane.
    check(
        "gate_clearance_lower_bound_m",
        min(f["pos_m"][0] for f in frames) - 0.014 - GATE - HALF,
        ">=",
        0.0005,
    )
    bounds = np.array(FLUME_BOUNDS)
    check("escaped_particles", np.count_nonzero(((x < bounds[:, 0]) | (x > bounds[:, 1])).any(2)), "==", 0)
    gate = np.array([f["gate_z_m"] for f in frames])
    check(
        "gate_penetrations",
        np.count_nonzero((abs(x[:, :, 0] - GATE) < HALF) & (x[:, :, 2] >= gate[:, None])),
        "==",
        0,
    )
    check(
        "min_buoy_sdf_m",
        min(
            buoy_sdf_local((pts - f["pos_m"]) @ rotation(f["quat_wxyz"])).min() for pts, f in zip(x, frames)
        ),
        ">=",
        -0.0001,
    )

    dense, _, df, _ = _simulate(dict(rho_buoy=2600.0))
    stone = dense["summary"]
    # Also count any secondary lift from the lowest point reached so far.
    z = np.array([f["pos_m"][2] for f in dense["frames"]])
    ratio = (z - np.minimum.accumulate(z)).max() / s["heave_m"]
    check("dense_min_keel_m", stone["min_keel_z_m"], "<=", 0.002)
    check("dense_final_keel_m", stone["final_keel_z_m"], "<=", 0.002)
    check("dense_heave_ratio", ratio, "<", 0.35)
    check("dense_min_sdf_m", stone["min_buoy_sdf_m"], ">=", -0.0001)
    check("dense_finite", df["finite"].all(), "==", True)
    pinned, _, pf, _ = _simulate(dict(rho_buoy=50 * p["rho_buoy"], pinned=True))

    def window(run):
        return np.array([f["downstream_ke_j"] for f in run["frames"][20:61]])

    energy = window(trace)
    control = window(pinned)
    shift = np.sum(abs(control - energy)) / energy.sum()
    check("pinned_mass_ratio", pinned["buoy"]["mass_kg"] / trace["buoy"]["mass_kg"], "==", 50.0)
    check("pinned_motion_m", np.ptp([f["pos_m"] for f in pinned["frames"]], axis=0).max(), "==", 0.0)
    check("pinned_kinetic_energy_shift", shift, ">=", 0.10)
    check("pinned_mean_ke_change", abs(control.mean() / energy.mean() - 1), ">=", 0.10)
    check("pinned_finite", pf["finite"].all(), "==", True)
    check("identical_fill", stone["n_fluid"] == pinned["summary"]["n_fluid"] == s["n_fluid"], "==", True)
    summary = s | dict(
        solve_s=elapsed,
        warm_steps=p["warm_steps"],
        total_substeps=total,
        submerged_fraction_bounds=draft,
        neighbor_comparisons=len(snapshots),
        max_force_error_n=fine["fb_n"].max(),
        max_torque_error_nm=fine["fb_nm"].max(),
    )
    return dict(
        all_passed=all(c["passed"] for c in checks.values()),
        summary=summary,
        ablation_dense_sink=stone | dict(rho_buoy=2600.0, max_rebound_ratio=ratio),
        ablation_heavy_twoway=pinned["summary"]
        | dict(
            mass_factor=50,
            pinned=True,
            region="x > 0.048 m, f20..f60 inclusive",
            relative_l1_ke_shift=shift,
            relative_mean_ke_change=control.mean() / energy.mean() - 1,
            nominal_mean_ke_j=energy.mean(),
            pinned_mean_ke_j=control.mean(),
        ),
        checks=checks,
    )


def main():
    start = perf_counter()
    trace, archive, fine, snapshots = _simulate(capture_lists=True)
    data = _pack(trace, archive)
    elapsed = perf_counter() - start
    print(f"Solve and compression {elapsed:.3f}s", flush=True)
    cert = certify(trace, data, fine, snapshots, elapsed)
    folder = Path(__file__).resolve().parent
    (folder / "fluid_particles.npz").write_bytes(data)
    (folder / "physics_trace.json").write_bytes(_encoded(trace))
    (folder / "physics_cert.json").write_text(json.dumps(cert, indent=2, allow_nan=False) + "\n")
    print(json.dumps(cert["summary"], indent=2))
    for name, c in cert["checks"].items():
        if not c["passed"]:
            print("FAIL", name, c)
    print(
        f"{len(cert['checks'])} checks including controls in {perf_counter() - start:.2f}s, all_passed={cert['all_passed']}"
    )
    return int(not cert["all_passed"])


if __name__ == "__main__":
    raise SystemExit(main())
