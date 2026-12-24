"""Draw showcase/media/provenance/physics_diagnostics.png by re-running Study 02's solver.

python3 verify/generate_provenance_physics_chart.py

Needs Pillow and numpy. Lines are all 1,152 substeps, because the peaks fall
between film frames. Dots are the 72 frames stored in physics_trace.json. The
frictionless curve is the same solver with one number changed, mu_horn = 0.
Every printed value is recomputed here and must match physics_cert.json.
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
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
    W,
    WATER as BLUE,
    scientific,
)

PHYSICS = ROOT / "worlds" / "provenance_scarf" / "physics"
OUT = ROOT / "showcase" / "media" / "provenance" / "physics_diagnostics.png"
SETTLED, WINDOW = 36, 38  # frames where the certificate starts its wrap and flutter checks
INNER = 7  # the strand whose motion the certificate compares with the hem

sys.dont_write_bytecode = True  # leave nothing behind in worlds/
sys.path.insert(0, str(PHYSICS))


def solve(params):
    """One full run, reduced to a value for every substep."""
    from solver import _simulate, _strain, _wrap, collider_sdf

    trace, fine = _simulate(params)
    x = fine["x"]
    gap, normal, owner = collider_sdf(x)
    load = (fine["contact"] * normal).sum(-1)
    slip = np.linalg.norm(fine["contact"] - load[..., None] * normal, axis=-1)
    return {
        "frames": trace["frames"],
        "gap": gap.min((1, 2)),
        "wrap": _wrap(normal, (load > 0) & (owner == 1)),
        "strain": 100 * _strain(x, trace["params"]).max((1, 2)),
        "normal": load.sum((1, 2)),
        "tangent": slip.sum((1, 2)),
        "hem": x[:, 0].mean(1),
        "inner": x[:, INNER].mean(1),
        "loaded": (load > 0).any((1, 2)),
    }


def expect(name, value, certified, tolerance=1e-9):
    if abs(value - certified) > tolerance:
        raise ValueError(f"{name}: the solver gives {value!r}, the certificate says {certified!r}")
    return certified


def lag(late, early, dt):
    late, early = late - late.mean(), early - early.mean()
    return (np.correlate(late, early, "full").argmax() - len(late) + 1) * dt


def main():
    trace = json.loads((PHYSICS / "physics_trace.json").read_text())
    cert = json.loads((PHYSICS / "physics_cert.json").read_text())
    params, facts, checks = trace["params"], cert["summary"], cert["checks"]
    if not cert["all_passed"]:
        raise ValueError("Certificate has failing checks, refusing to draw a badge")
    with ProcessPoolExecutor(2) as pool:
        silk, bare = pool.map(solve, (params, {**params, "mu_horn": 0.0}))
    if silk["frames"] != trace["frames"]:
        raise ValueError("The solver no longer reproduces physics_trace.json")

    mu, steps = params["mu_horn"], params["substeps_per_frame"]
    dt = facts["duration_s"] / facts["total_substeps"]
    t = np.arange(facts["total_substeps"] + 1) * dt
    stored = np.arange(0, facts["total_substeps"], steps)
    settled, window = SETTLED * steps, WINDOW * steps
    line = lambda values, start=0, stop=None: list(zip(t[start:stop], values[start:stop]))
    dots = lambda values, start=0: [(t[k], values[k]) for k in stored if k >= start]

    hit = int(silk["loaded"].argmax())
    impact = expect("first contact", hit / steps, checks["impact_frame"]["value"])
    hit = t[hit]
    peak_wrap = expect("peak wrap", silk["wrap"].max(), facts["max_wrap_angle_deg"])
    held_wrap = expect("sustained wrap", silk["wrap"][settled:].min(), checks["sustained_wrap_deg"]["value"])
    launch = expect("launch clearance", silk["gap"][0], checks["launch_clearance_m"]["value"])
    blown = expect("control", bare["gap"][stored[-1]], checks["frictionless_final_gap_m"]["value"])
    strain = expect("strain", silk["strain"].max(), 100 * facts["max_strain"])
    force = expect("contact force", silk["normal"].max(), facts["peak_contact_force_n"])
    ratio = expect("capstan ratio", np.exp(mu * np.radians(peak_wrap)), facts["peak_capstan_ratio"])
    swing = silk["hem"][stored[WINDOW:], 2]
    flutter = expect("flutter", np.ptp(swing), facts["tail_flutter_amp_m"])
    sideways, upward = (
        expect(f"{name} lag", lag(silk["hem"][window:, axis], silk["inner"][window:, axis], dt), checks[key]["value"])
        for name, axis, key in (("lateral", 1, "lateral_wave_lag_s"), ("vertical", 2, "vertical_wave_lag_s"))
    )
    # The control lets go for good after its last loaded substep.
    gone = int(np.ceil((np.flatnonzero(bare["loaded"])[-1] + 1) / steps))

    sheet = Sheet()
    columns = [(70, 452), (548, 930), (1026, 1404)]
    heads = (
        ("Approach and capstan catch", "No node is pinned. Friction alone holds the scarf."),
        ("Inextensible cloth, one-way contact", "Yarns keep their length. Friction stays inside its cone."),
        ("Tail flutter and travelling waves", f"The free hem never settles in a {facts['mean_wind_mps']:.2f} m/s wind"),
    )
    for (x0, x1), (title, subtitle) in zip(columns, heads):
        sheet.line([(x0 - 34, 30), (x1, 30)], AXIS, 1)
        sheet.text(x0 - 34, 58, title, 18, INK, medium=True)
        sheet.text(x0 - 34, 79, subtitle, 12, MUTED)
    upper, lower = (122, 262), (314, 448)
    whole, seconds = (0, 3), (0, 0.5, 1, 1.5, 2, 2.5, 3)

    def threshold(plot, value, label, x, **place):
        x0, _, x1, _ = plot.box
        y = plot.at(0, value)[1]
        sheet.dashes(x0, y, x1, y, SOFT)
        plot.note(x, value, label, color=SOFT, **{"dy": -7, "size": 11, **place})

    # 1. The wrap jumps as single yarns touch down and lift off, so it is
    # drawn as solved and never smoothed.
    x0, x1 = columns[0]
    wrap = Plot(
        sheet, (x0, upper[0], x1, upper[1]), whole, (0, 260), seconds, (0, 100, 200), "Horn wrap angle, degrees"
    )
    wrap.release(hit)
    threshold(wrap, checks["max_wrap_angle_deg"]["threshold"], "Must exceed 100°", 0, dx=2)
    wrap.curve(line(silk["wrap"]), BLUE)
    wrap.dots(dots(silk["wrap"]), BLUE)
    top = int(silk["wrap"].argmax())
    wrap.marker(t[top], peak_wrap, BLUE)
    wrap.note(t[top], peak_wrap, f"{peak_wrap:.1f}° peak", 10, -5)
    wrap.note(3, held_wrap, f"Never below {held_wrap:.1f}° from frame {SETTLED}", 0, 19, "r", SOFT, 11)
    wrap.note(hit, 0, f"First contact, f{impact:.1f}", -7, -7, "r", SOFT, 11)

    gap = Plot(
        sheet,
        (x0, lower[0], x1, lower[1]),
        whole,
        (0, 15),
        seconds,
        (0, 5, 10, 15),
        "Smallest clearance to the horn, m",
        "Time, s",
    )
    gap.release(hit)
    gap.curve(line(bare["gap"], 0, stored[-1] + 1), AMBER)
    gap.dots(dots(bare["gap"]), AMBER)
    gap.curve(line(np.maximum(silk["gap"], 0)), BLUE)
    gap.dots(dots(np.maximum(silk["gap"], 0)), BLUE)
    gap.marker(0, launch, BLUE)
    gap.note(0, launch, f"{launch:.2f} m at launch", 9, -7)
    gap.marker(t[stored[-1]], blown, AMBER)
    gap.note(t[stored[-1]], blown, f"μ = 0 blows {blown:.2f} m away", -24, 0, "r")
    gap.note(t[stored[-1]], blown, f"Off the horn by f{gone}", -73, 16, "r", SOFT, 11)
    gap.note(3, 0, f"μ = {mu:g} silk stays on the horn", 0, -9, "r")

    # 2. The friction limit is mu times the solved normal force.
    x0, x1 = columns[1]
    stretch = Plot(
        sheet, (x0, upper[0], x1, upper[1]), whole, (0, 3), seconds, (0, 1, 2, 3), "Largest yarn strain, %"
    )
    stretch.release(hit)
    threshold(stretch, 100 * checks["warp_max_strain"]["threshold"], "Inextensibility limit 2.5%", 0, dx=2)
    stretch.curve(line(silk["strain"]), BLUE)
    stretch.dots(dots(silk["strain"]), BLUE)
    top = int(silk["strain"].argmax())
    stretch.marker(t[top], strain, BLUE)
    stretch.note(t[top], strain, f"{strain:.2f}% peak", 0, -13, "m")

    contact = Plot(
        sheet,
        (x0, lower[0], x1, lower[1]),
        whole,
        (0, 20),
        seconds,
        (0, 5, 10, 15, 20),
        "Contact force, N",
        "Time, s",
    )
    contact.release(hit)
    contact.curve(line(silk["normal"]), BLUE)
    contact.curve(line(silk["tangent"]), GREEN)
    limit = [contact.at(*sample) for sample in line(mu * silk["normal"])]
    for i in range(0, len(limit) - 4, 9):  # dashed along the time axis
        sheet.line(limit[i : i + 6], SOFT, 1.5)
    contact.dots(dots(silk["normal"]), BLUE)
    contact.dots(dots(silk["tangent"]), GREEN)
    top = int(silk["normal"].argmax())
    contact.marker(t[top], force, BLUE)
    contact.note(t[top], force, f"{force:.1f} N peak", 12, 4)
    for x, color, name in ((694, BLUE, "Normal F_{n}"), (782, SOFT, "Limit μF_{n}"), (864, GREEN, "Friction F_{t}")):
        if color is SOFT:
            sheet.dashes(x - 21, lower[0] - 15, x - 5, lower[0] - 15, color, on=4, off=2)
        else:
            sheet.line([(x - 21, lower[0] - 15), (x - 5, lower[0] - 15)], color, 2)
        sheet.text(x, lower[0] - 11, name, 11, SOFT)
    contact.note(3, 12.6, f"Limiting capstan ratio e^{{μθ}} = {ratio:.1f}", 0, 0, "r", SOFT, 11)
    phantom = checks["phantom_force_n"]["value"]
    contact.note(3, 12.6, f"{phantom:g} N on any node over 1 mm from the horn", 0, 16, "r", SOFT, 11)

    # 3. The certificate measures flutter on stored frames and lag on substeps.
    x0, x1 = columns[2]
    late, ticks = (1, 3), (1, 1.5, 2, 2.5, 3)
    start = round(1 / dt)
    tail = Plot(
        sheet, (x0, upper[0], x1, upper[1]), late, (-0.8, 0.8), ticks, (-0.8, -0.4, 0, 0.4, 0.8), "Free hem position, m"
    )
    tail.release(t[window])
    for axis, color in ((1, GREEN), (2, BLUE)):
        tail.curve(line(silk["hem"][:, axis], start), color)
        tail.dots(dots(silk["hem"][:, axis], start), color)
    for pick in (swing.argmin(), swing.argmax()):
        tail.marker(t[stored[WINDOW + pick]], swing[pick], BLUE)
    tail.note(3, 0.8, f"{flutter:.3f} m vertical swing, frames {WINDOW}–71", 0, 14, "r")
    for x, color, name in ((x1 - 122, BLUE, "Vertical z"), (x1 - 42, GREEN, "Lateral y")):
        sheet.line([(x - 21, upper[0] - 15), (x - 5, upper[0] - 15)], color, 2)
        sheet.text(x, upper[0] - 11, name, 11, SOFT)

    wave = Plot(
        sheet,
        (x0, lower[0], x1, lower[1]),
        late,
        (-0.4, 0.6),
        ticks,
        (-0.4, -0.2, 0, 0.2, 0.4, 0.6),
        "Lateral swing about its mean, m",
        "Time, s",
    )
    wave.release(t[window])
    for key, color in (("inner", AMBER), ("hem", GREEN)):
        motion = silk[key][:, 1] - silk[key][window:, 1].mean()
        wave.curve(line(motion, window), color)
    inside = 100 * INNER * params["length_m"] / (params["nu"] - 1)
    for x, color, name in ((x1 - 146, AMBER, f"{inside:.0f} cm inside"), (x1 - 48, GREEN, "Free hem")):
        sheet.line([(x - 21, lower[0] - 15), (x - 5, lower[0] - 15)], color, 2)
        sheet.text(x, lower[0] - 11, name, 11, SOFT)
    wave.note(3, 0.6, f"Hem trails by {1000 * sideways:.0f} ms ({1000 * upward:.0f} ms vertically)", 0, 14, "r")
    wave.note(t[window], 0, "Compared", -8, -4, "r", SOFT, 11)
    wave.note(t[window], 0, f"from f{WINDOW}", -8, 11, "r", SOFT, 11)

    passed = sum(c["passed"] for c in checks.values())
    sheet.line([(36, 498), (W - 36, 498)], AXIS, 1)
    residuals = (
        f"{facts['total_substeps']:,} substeps",
        f"momentum residual {scientific(checks['momentum_residual_n']['value'])} N",
        f"friction excess {scientific(checks['friction_excess_n']['value'])} N",
        f"min SDF {scientific(checks['sdf_min_m']['value']).replace('-', '−')} m",
    )
    sheet.text(36, 522, f"{passed}/{len(checks)} checks", 13, INK, medium=True)
    sheet.text(128, 522, "  ·  ".join(residuals), 12, SOFT)
    sheet.text(W - 36, 522, "Lines are every substep. Dots are the 72 stored frames.", 11, MUTED, "r")

    sheet.save(OUT)
    print(f"Wrote {OUT.relative_to(ROOT)} ({W}x{H}), {passed}/{len(checks)} checks, control off by frame {gone}")


if __name__ == "__main__":
    main()
