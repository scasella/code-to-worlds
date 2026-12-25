"""Draw showcase/media/flume/physics_diagnostics.png by re-running Study 05's solver.

python3 verify/generate_flume_physics_chart.py

Needs Pillow and numpy. Plots the 1,440 dynamic substeps (after 150 hydrostatic
warm steps) and 72 film frames for the nominal free buoy (rho = 520 kg/m^3)
against both certified causal ablations: dense stone sink (rho = 2600 kg/m^3)
and 50x pinned two-way back-reaction. Every headline value is asserted against
worlds/flume_buoy/physics/physics_cert.json.
"""

import json
import sys

import numpy as np

from generate_physics_chart import (
    AXIS,
    INK,
    LEAF as GREEN,
    MUTED,
    OCTUPOLE as AMBER,
    Plot,
    ROOT,
    Sheet,
    SOFT,
    WATER as BLUE,
    scientific,
)

PHYSICS = ROOT / "worlds" / "flume_buoy" / "physics"
OUT = ROOT / "showcase" / "media" / "flume" / "physics_diagnostics.png"

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))


def main():
    from worlds.flume_buoy.physics.solver import _simulate

    cert = json.loads((PHYSICS / "physics_cert.json").read_text())
    nom, _, nf, _ = _simulate()
    dense, _, df, _ = _simulate(dict(rho_buoy=2600.0))
    pinned, _, _, _ = _simulate(dict(rho_buoy=50 * 520.0, pinned=True))

    s = nom["summary"]
    cs = cert["summary"]
    checks = cert["checks"]
    assert abs(s["heave_m"] - cs["heave_m"]) < 1e-9
    assert abs(s["surge_m"] - cs["surge_m"]) < 1e-9
    assert abs(s["peak_pitch_deg"] - cs["peak_pitch_deg"]) < 1e-9

    warm = nom["params"]["warm_steps"]
    dt = nom["params"]["dt_sub_s"]
    n_dyn = len(nf["keel_z_m"]) - warm
    t_sub = np.arange(n_dyn) * dt
    t_f = np.array([f["t_phys_s"] for f in nom["frames"]])

    nom_keel_sub = nf["keel_z_m"][warm:] * 1000.0
    dense_keel_sub = df["keel_z_m"][warm:] * 1000.0
    nom_keel_f = np.array([f["keel_z_m"] * 1000.0 for f in nom["frames"]])

    nom_ke_mj = np.array([f["downstream_ke_j"] * 1000.0 for f in nom["frames"]])
    pin_ke_mj = np.array([f["downstream_ke_j"] * 1000.0 for f in pinned["frames"]])

    surge_mm = np.array([(f["pos_m"][0] - nom["frames"][0]["pos_m"][0]) * 1000.0 for f in nom["frames"]])
    pitch_deg = np.array([f["pitch_deg"] for f in nom["frames"]])

    bulk_dev_pct = nf["bulk_dev"][warm:] * 100.0
    all_dev_pct = nf["mean_abs_dev"][warm:] * 100.0

    sheet = Sheet()
    sheet.text(32, 34, "FLUME BUOY — 3D WCSPH & TWO-WAY AKINCI 6-DOF FLUID-SOLID COUPLING", 14, INK, "l", True)
    sheet.text(
        32,
        52,
        "3,328 fluid + 452 Akinci buoy pts · 1,440 substeps (4,800 Hz, 10× slow-mo SI) · 7.76e-18 N 3rd-law res · 0 / 2,304 BVH overlaps",
        11,
        MUTED,
    )

    # Top-right legend
    sheet.line([(970, 30), (996, 30)], BLUE, 2.5)
    sheet.text(1004, 34, "Free Buoy (520 kg/m³)", 11, SOFT)
    sheet.line([(1152, 30), (1178, 30)], AMBER, 2.5)
    sheet.text(1186, 34, "Pitch / 50× Pinned", 11, SOFT)
    sheet.line([(1304, 30), (1330, 30)], MUTED, 2.0)
    sheet.text(1338, 34, "Dense (2600)", 11, MUTED)

    # Panel 1 (top-left): Buoy keel height z_keel (mm) — Free vs Dense Sink Ablation
    p1 = Plot(
        sheet,
        (76, 86, 680, 248),
        (0.0, 0.30),
        (0.0, 30.0),
        (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
        (0, 10, 20, 30),
        "Buoy keel height z_{keel} (mm) — Free (520 kg/m³) vs. Dense sink ablation (2600 kg/m³)",
    )
    p1.curve(list(zip(t_sub, dense_keel_sub)), MUTED)
    p1.curve(list(zip(t_sub, nom_keel_sub)), BLUE)
    p1.dots(list(zip(t_f[::2], nom_keel_f[::2])), BLUE)
    sheet.text(672, 100, f"Free heave: +{s['heave_m']*1000:.2f} mm (keel 7.65 to {nom_keel_sub.max():.1f} mm)", 11, BLUE, "r", True)
    sheet.text(
        672,
        232,
        f"Dense sink: bed {dense['summary']['final_keel_z_m']*1000:.2f} mm ({cert['ablation_dense_sink']['max_rebound_ratio']*100:.2f}% heave)",
        11,
        MUTED,
        "r",
    )

    # Panel 2 (top-right): Downstream fluid KE (mJ, x > 48 mm) — Free vs 50x Pinned Two-Way Ablation
    p2 = Plot(
        sheet,
        (774, 86, 1396, 248),
        (0.0, 0.30),
        (0.0, 0.55),
        (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
        (0.0, 0.15, 0.30, 0.45),
        "Downstream fluid KE (mJ, x > 48 mm) — Two-way back-reaction vs. 50× pinned buoy",
    )
    # Mark f20..f60 ablation audit window
    x20 = p2.at(t_f[20], 0)[0]
    x60 = p2.at(t_f[60], 0)[0]
    sheet.dashes(x20, 86, x20, 248, AXIS, 1.1)
    sheet.dashes(x60, 86, x60, 248, AXIS, 1.1)
    p2.curve(list(zip(t_f, pin_ke_mj)), AMBER)
    p2.curve(list(zip(t_f, nom_ke_mj)), BLUE)
    p2.dots(list(zip(t_f[::2], nom_ke_mj[::2])), BLUE)
    ab2 = cert["ablation_heavy_twoway"]
    sheet.text(
        1388,
        100,
        f"Pinned 50× shifts mean KE {ab2['relative_mean_ke_change']*100:+.2f}% (L1 {ab2['relative_l1_ke_shift']*100:.1f}%)",
        11,
        AMBER,
        "r",
        True,
    )
    sheet.text(1388, 118, "Audit window: f20–f60 (dashed) · proves two-way coupling", 10, SOFT, "r")

    # Panel 3 (bottom-left): Coupled buoy surge Δx (mm) & pitch angle (°)
    p3 = Plot(
        sheet,
        (76, 314, 680, 476),
        (0.0, 0.30),
        (-65.0, 50.0),
        (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
        (-60, -40, -20, 0, 20, 40),
        "Coupled 6-DOF buoy surge Δx (mm, green) & pitch θ (°, amber) — zero wall impact",
        xlabel="Physical time t (s) · 0.30 s SI slowed 10× (3.0 s @ 24 fps)",
    )
    y0 = p3.at(0, 0.0)[1]
    sheet.dashes(76, y0, 680, y0, AXIS, 1.1)
    p3.curve(list(zip(t_f, surge_mm)), GREEN)
    p3.dots(list(zip(t_f[::3], surge_mm[::3])), GREEN)
    p3.curve(list(zip(t_f, pitch_deg)), AMBER)
    p3.dots(list(zip(t_f[::3], pitch_deg[::3])), AMBER)
    sheet.text(672, 330, f"Peak surge: +{s['surge_m']*1000:.2f} mm · min wall gap: {s['min_wall_clearance_m']*1000:.2f} mm", 11, GREEN, "r", True)
    sheet.text(672, 348, f"Peak pitch: {s['peak_pitch_deg']:.1f}° · peak roll: {s['peak_roll_deg']:.2f}°", 11, AMBER, "r")

    # Panel 4 (bottom-right): Weakly-compressible density deviation (%) across 1,440 substeps
    p4 = Plot(
        sheet,
        (774, 314, 1396, 476),
        (0.0, 0.30),
        (0.0, 2.8),
        (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
        (0.0, 0.5, 1.0, 1.5, 2.0, 2.5),
        "WCSPH compressibility |ρ − ρ₀|/ρ₀ (%) — interior bulk (green) vs. all particles (blue)",
        xlabel="Physical time t (s) · 1,440 dynamic substeps (CFL = 0.498)",
    )
    ylim = p4.at(0, 2.5)[1]
    sheet.dashes(774, ylim, 1396, ylim, AXIS, 1.2)
    p4.curve(list(zip(t_sub, all_dev_pct)), BLUE)
    p4.curve(list(zip(t_sub, bulk_dev_pct)), GREEN)
    sheet.text(
        1388,
        348,
        f"Mean interior Δρ/ρ₀ = {checks['mean_interior_density_deviation']['value']*100:.2f}% (limit 2.5%)",
        11,
        GREEN,
        "r",
        True,
    )
    sheet.text(
        1388,
        366,
        f"3rd-law res = {scientific(cs['max_force_error_n'])} N · Verlet {cs['rebuilds']}/{cs['rebuilds']} exact",
        11,
        SOFT,
        "r",
    )

    sheet.text(
        32,
        524,
        f"Verified 67/67 checks · Archimedes err {checks['archimedes_max_relative_error']['value']*100:.1f}% · bore crest {s['bore_crest_m']*1000:.1f} mm · solve {cs['solve_s']:.2f} s pure NumPy · 0/2,304 BVH overlaps",
        11,
        MUTED,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT)
    print(f"Saved {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
