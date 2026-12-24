"""Draw showcase/media/celadon/physics_diagnostics.png by re-running Study 03's solver.

python3 verify/generate_celadon_physics_chart.py

Needs Pillow and numpy. Lines are all 1,440 substeps. Dots are the 72 frames
stored in physics_trace.json. The grey control is the same solver launched at a
quarter of the speed, exactly as verify_physics.py runs it. Every certified value
printed here is recomputed first and must match physics_cert.json.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import sys

import numpy as np

from generate_physics_chart import (
    AXIS,
    H,
    INK,
    LEAF as GREEN,
    MUTED,
    OCTUPOLE as AMBER,
    Plot,
    ROOT,
    Sheet,
    SOFT,
    SURFACE,
    W,
    WATER as BLUE,
    font,
    scientific,
)

PHYSICS = ROOT / "worlds" / "celadon_shatter" / "physics"
OUT = ROOT / "showcase" / "media" / "celadon" / "physics_diagnostics.png"
CONTROL = 0.25  # the launch speed of the ablation in verify_physics.py

sys.dont_write_bytecode = True  # leave nothing behind in worlds/
sys.path.insert(0, str(PHYSICS))


def solve(params, v_scale):
    """One full run, reduced to a value for every substep."""
    import solver
    from verify_physics import _floor

    history = {}

    class Wave(solver._Wave):
        """The solver keeps only each bond's final peak, so note it on the way."""

        def advance(self, step):
            snapped = super().advance(step)
            history[step] = self.peak.max()
            return snapped

    solver._Wave = Wave
    trace, fine = solver._simulate(params, v_scale=v_scale)
    x, v, w, q, wave, dt = (fine[k] for k in ("x", "v", "w", "q", "wave", "dt"))
    steps, shards = len(x), fine["bowl"].shards
    stress = np.zeros(steps)
    for step, peak in history.items():
        stress[step:] = peak

    mass = np.array([s.mass for s in shards])
    ball, radius = trace["summary"]["sphere_mass_kg"], trace["params"]["sphere_radius_m"]
    energy = 0.5 * (np.r_[mass, ball] * (v * v).sum(-1)).sum(1) + 0.2 * ball * radius**2 * (w[:, -1] ** 2).sum(-1)
    for i, shard in enumerate(shards):
        spin = np.einsum("nji,nj->ni", solver._rotation(q[:, i]), w[:, i])
        energy += 0.5 * np.einsum("ni,ij,nj->n", spin, shard.inertia, spin)

    slate = np.zeros(steps)  # impulse along x that the slate gives back
    strikes, bounces, midair = [], [], []
    broken = np.isfinite(wave.broken)
    last = wave.broken[broken].max() if broken.any() else np.inf
    for step, c in fine["records"]:
        slate[step] = c["impulse"][c["floor"], 0].sum()
        loaded = c["normal"] > 0
        if (c["ball"] & ~c["floor"] & loaded).any():
            strikes.append(step)
        bounces += [(c["speed_after"][k], step) for k in np.flatnonzero(c["ball"] & c["floor"] & loaded)]
        if step > last:  # the certificate's own test for a contact in flight
            points = c["points"]
            hits = ~c["floor"] & ~c["ball"] & (points[:, 2] > 0.02) & (c["normal"] > 1e-6)
            midair += [(step, 100 * np.hypot(*points[k, :2])) for k in np.flatnonzero(hits)]
    return {
        "frames": trace["frames"],
        "dt": dt,
        "broken": (wave.broken[None] <= np.arange(steps)[:, None]).sum(1),
        "stress": stress / 1e6,
        "sphere": ball * v[:, -1, 0],
        "shards": v[:, :-1, 0] @ mass,
        "slate": slate,
        "energy": energy,
        "drop": v[-1, -1, 0] - v[0, -1, 0],
        "reach": 100 * np.linalg.norm(x[:, :-1, :2], axis=2),
        "low": _floor(fine),
        "ball_low": 1000 * (x[:, -1, 2] - radius),
        "strike": strikes[0],
        "bounce": max(bounces),
        "midair": midair,
        "splits": len(fine["splits"]),
        "released": wave.spent,
        "stored": wave.available,
    }


def expect(name, value, certified, tolerance=1e-9):
    if abs(value - certified) > tolerance:
        raise ValueError(f"{name}: the solver gives {value!r}, the certificate says {certified!r}")
    return certified


def signed(value, digits=3):
    return f"{value:+.{digits}f}".replace("-", "−")


def main():
    trace = json.loads((PHYSICS / "physics_trace.json").read_text())
    cert = json.loads((PHYSICS / "physics_cert.json").read_text())
    params, facts, checks = trace["params"], cert["summary"], cert["checks"]
    value = lambda name: checks[name]["value"]
    if not cert["all_passed"]:
        raise ValueError("Certificate has failing checks, refusing to draw a badge")
    with ProcessPoolExecutor(2) as pool:
        full, slow = pool.map(solve, (params, params), (1.0, CONTROL))
    if full["frames"] != trace["frames"]:
        raise ValueError("The solver no longer reproduces physics_trace.json")

    dt, total, steps = 1000 * full["dt"], facts["total_substeps"], facts["substeps_per_frame"]
    t = np.arange(total + 1) * dt
    stored = np.arange(0, total, steps)
    line = lambda values: list(zip(t, values))
    dots = lambda values: [(t[k], values[k]) for k in stored]

    hit, bonds = full["strike"], facts["n_bonds"]
    impact = expect("impact", t[hit], 1000 * facts["impact_time_s"])
    first, final = (1000 * facts[f"fracture_{end}_s"] for end in ("first", "last"))
    expect("first crack", t[(full["broken"] > 0).argmax()], first)
    expect("last crack", t[(full["broken"] == bonds).argmax()], final)
    expect("control bonds", slow["broken"][-1], value("control_broken_bonds"))
    critical = params["sigma_crit_pa"] / 1e6
    held = expect("control stress", slow["stress"][-1], value("control_peak_pa") / 1e6)
    drop = expect("sphere", full["drop"], value("sphere_delta_vx_mps"))
    splits = expect("splits", full["splits"], value("split_events"))
    released = expect("released", full["released"], value("released_energy_j"))
    expect("stored", full["stored"], checks["released_energy_j"]["threshold"])
    reach = expect("scatter", full["reach"].max(), 100 * facts["scatter_radius_m"])
    midair = expect("mid-air", len(full["midair"]), value("midair_shard_contacts"))
    expect("lowest shard", full["low"].min(), value("min_shard_z_m"), 1e-15)
    rebound = expect("rebound", full["bounce"][0], value("sphere_slate_rebound_mps"))
    # Along x the slate is the only outside force, so its friction must explain
    # every change in the total, substep by substep.
    momentum = full["sphere"] + full["shards"]
    expect("momentum balance", abs(np.diff(momentum) - full["slate"][1:]).max(), 0, 1e-12)
    given, taken = (full[key][hit] - full[key][hit - 1] for key in ("sphere", "shards"))

    sheet = Sheet()
    columns = [(70, 452), (548, 930), (1026, 1404)]
    heads = (
        ("Stress wave and quarter-speed control", "Launched at 0.25×, the same sphere breaks nothing."),
        ("Momentum transfer and dissipation", "Along x, friction on the slate is the only outside force."),
        ("Debris scatter and slate contact", f"All {value('shards_with_slate_friction')} shards slide on the slate. None sinks into it."),
    )
    for (x0, x1), (title, subtitle) in zip(columns, heads):
        sheet.line([(x0 - 34, 30), (x1, 30)], AXIS, 1)
        sheet.text(x0 - 34, 58, title, 18, INK, medium=True)
        sheet.text(x0 - 34, 79, subtitle, 12, MUTED)
    upper, lower = (122, 262), (314, 448)
    whole, ticks = (0, 600), range(0, 601, 100)

    def legend(right, y, entries):
        """Name each colour in the plot's header line, ending at the right edge."""
        for color, name in reversed(entries):
            x = right - font(11).getlength(name)
            sheet.text(x, y, name, 11, SOFT)
            if color is INK:
                sheet.dot(x - 8, y - 4, INK, r=2.4)
            else:
                sheet.line([(x - 21, y - 4), (x - 5, y - 4)], color, 2)
            right = x - 35

    # 1. Bonds snap once their stress passes the threshold. The control never gets there.
    x0, x1 = columns[0]
    crack = Plot(sheet, (x0, upper[0], x1, upper[1]), whole, (0, 120), ticks, (0, 35, 70, 105), "Broken ceramic bonds")
    crack.release(impact)
    crack.curve(line(slow["broken"]), SOFT)
    crack.dots(dots(slow["broken"]), SOFT)
    crack.curve(line(full["broken"]), BLUE)
    crack.dots(dots(full["broken"]), BLUE)
    crack.marker(final, bonds, BLUE)
    crack.note(final, bonds, f"All {bonds} broken in {final - first:.1f} ms", 10, 20)
    crack.note(final, bonds, f"{first:.1f} to {final:.1f} ms, frames 14–18", 10, 36, "l", SOFT, 11)
    crack.note(impact, 0, f"Strike, {impact:.0f} ms", -7, -9, "r", SOFT, 11)
    crack.note(600, 0, f"0.25× control: 0 / {bonds}", 0, -9, "r")
    legend(x1, upper[0] - 11, ((BLUE, "Full speed"), (SOFT, "0.25× control")))

    stress = Plot(
        sheet,
        (x0, lower[0], x1, lower[1]),
        whole,
        (0, 60),
        ticks,
        (0, 20, 40, 60),
        "Highest bond stress so far, MPa",
        "Physical time, ms",
    )
    stress.release(impact)
    y = stress.at(0, critical)[1]
    sheet.dashes(x0, y, x1, y, SOFT)
    stress.curve(line(slow["stress"]), SOFT)
    stress.dots(dots(slow["stress"]), SOFT)
    stress.curve(line(full["stress"]), BLUE)
    stress.dots(dots(full["stress"]), BLUE)
    peak = int((full["stress"] == full["stress"].max()).argmax())
    stress.marker(t[peak], full["stress"][peak], BLUE)
    stress.note(t[peak], full["stress"][peak], f"{full['stress'][peak]:.1f} MPa", 11, 18)
    stress.note(600, critical, f"Ceramic breaks above {critical:g} MPa", 0, -8, "r", SOFT, 11)
    stress.note(t[slow["strike"]], held, f"Control peaks at {held:.1f} MPa", -10, 13, "r")

    # 2. The strike moves momentum. The splits that follow conserve it.
    x0, x1 = columns[1]
    push = Plot(sheet, (x0, upper[0], x1, upper[1]), whole, (0, 1.2), ticks, (0, 0.4, 0.8, 1.2), "Momentum along x, N·s")
    push.release(impact)
    for key, color in (("shards", GREEN), ("sphere", AMBER)):
        push.curve(line(full[key]), color)
        push.dots(dots(full[key]), color)
    limit = [push.at(*sample) for sample in line(momentum)]
    for i in range(0, len(limit) - 4, 15):  # dashed along the time axis
        sheet.line(limit[i : i + 10], SOFT, 1.5)
    push.note(600, 1.2, f"Strike: sphere {signed(given)}, shards {signed(taken)}", 0, 14, "r")
    push.note(600, 1.2, f"The slate takes the other {-given - taken:.3f} by friction", 0, 30, "r", SOFT, 11)
    skid = t[full["bounce"][1]]
    push.note(skid, 0, "Topspin grips", 5, -20, "l", SOFT, 11)
    push.note(skid, 0, "the slate here", 5, -7, "l", SOFT, 11)
    x, bottom = push.at(skid, 0)
    sheet.line([(x, push.at(0, 0.32)[1]), (x, bottom - 3)], AXIS, 1)
    legend(x1, upper[0] - 11, ((SOFT, "Total"), (AMBER, "Sphere"), (GREEN, "42 shards")))

    joules = Plot(
        sheet,
        (x0, lower[0], x1, lower[1]),
        whole,
        (0, 2.5),
        ticks,
        (0, 0.5, 1, 1.5, 2, 2.5),
        "Kinetic energy of sphere and shards, J",
        "Physical time, ms",
    )
    joules.release(impact)
    joules.curve(line(full["energy"]), BLUE)
    joules.dots(dots(full["energy"]), BLUE)
    joules.marker(t[hit - 1], full["energy"][hit - 1], BLUE)
    joules.note(t[hit - 1], full["energy"][hit - 1], f"{full['energy'][hit - 1]:.2f} J at the strike", 12, 5)
    joules.note(final, full["energy"][full["broken"].argmax()], f"{splits} splits release {released:.3f} J of stored strain", 4, -17)
    joules.note(600, 1.5, "No contact ever adds energy", 0, -7, "r", SOFT, 11)
    joules.note(600, 0.5, f"Bounces and sliding (μ = {params['mu_slate']:g}) take the rest", 0, -7, "r", SOFT, 11)

    # 3. Every shard, not only the furthest one.
    x0, x1 = columns[2]
    fan = Plot(
        sheet, (x0, upper[0], x1, upper[1]), whole, (0, 72), ticks, (0, 20, 40, 60), "Distance from the bowl’s axis, cm"
    )
    fan.release(impact)
    dim = tuple(round(0.55 * c + 0.45 * s) for c, s in zip(GREEN, SURFACE))
    for path in full["reach"].T:
        sheet.line([fan.at(*sample) for sample in line(path)[::4]], dim, 1)
    outer = full["reach"].max(1)
    fan.curve(line(outer), GREEN)
    fan.dots(dots(outer), GREEN)
    fan.marker(600, reach, GREEN)
    fan.note(600, 60, f"{reach:.1f} cm at {t[-1]:.0f} ms", 0, -6, "r")
    for step, distance in full["midair"]:
        sheet.dot(*fan.at(t[step], distance), INK, r=2.4, ring=1.2)
    legend(x1, upper[0] - 11, ((INK, f"{midair} mid-air contacts"),))

    rest = Plot(
        sheet,
        (x0, lower[0], x1, lower[1]),
        whole,
        (0, 60),
        ticks,
        (0, 20, 40, 60),
        "Lowest point above the slate, mm",
        "Physical time, ms",
    )
    rest.release(impact)
    rest.curve(line(1000 * full["low"]), GREEN)
    rest.dots(dots(1000 * full["low"]), GREEN)
    rest.curve(line(full["ball_low"]), AMBER)
    rest.dots(dots(full["ball_low"]), AMBER)
    rest.note(600, 20, f"Lands at {skid:.0f} ms, rebounds at {rebound:.3f} m/s", 0, -8, "r")
    rest.note(600, 20, "Then it rolls up over fallen shards", 0, 16, "r", SOFT, 11)
    legend(x1, lower[0] - 11, ((AMBER, "Sphere"), (GREEN, "Lowest shard")))

    passed = sum(c["passed"] for c in checks.values())
    sheet.line([(36, 498), (W - 36, 498)], AXIS, 1)
    power = lambda name: scientific(value(name)).replace("-", "−")
    residuals = (
        f"{total:,} substeps",
        f"volume partition {power('partition_relative_error')}",
        f"fracture momentum {power('fracture_linear_error_ns')} N·s",
        f"cone excess {power('max_cone_excess_ns')} N·s",
        f"min z {power('min_shard_z_m')} m",
    )
    sheet.text(36, 522, f"{passed}/{len(checks)} checks", 13, INK, medium=True)
    sheet.text(128, 522, "  ·  ".join(residuals), 12, SOFT)
    sheet.text(W - 36, 522, "Lines are every substep. Dots are the 72 stored frames.", 11, MUTED, "r")

    sheet.save(OUT)
    print(f"Wrote {OUT.relative_to(ROOT)} ({W}x{H}), {passed}/{len(checks)} checks")
    print(f"Sphere {drop:.3f} m/s over the shot, {given / facts['sphere_mass_kg']:.3f} m/s of it at the strike")


if __name__ == "__main__":
    main()
