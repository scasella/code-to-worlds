"""Draw showcase/media/physics_diagnostics.png from the solved trace and its certificate.

python3 verify/generate_physics_chart.py

Needs only Pillow. Dots are the 72 frames stored in physics_trace.json. Curves
between them come from the trace's own velocities, or from the frequency and
damping in physics_cert.json. Nothing here re-runs or re-tunes the solver.
"""

import json
from math import cos, exp, pi
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PHYSICS = ROOT / "worlds" / "votive_dew" / "physics"
OUT = ROOT / "showcase" / "media" / "physics_diagnostics.png"

W, H, SS = 1440, 540, 4  # marks are drawn at SS times the size, text at 1:1
SURFACE = (9, 10, 12)
INK, SOFT, MUTED = (244, 241, 234), (186, 181, 170), (142, 138, 128)
GRID, AXIS = (27, 29, 33), (58, 60, 65)
# Water, leaf, octupole. Validated for colour vision deficiency on SURFACE.
WATER, LEAF, OCTUPOLE = (57, 135, 229), (25, 158, 112), (201, 133, 0)

FONTS = (
    ("/System/Library/Fonts/HelveticaNeue.ttc", 0, 10),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0, 0),
    ("C:/Windows/Fonts/arial.ttf", 0, 0),
)


def font(size, medium=False):
    for path, regular, strong in FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size, index=strong if medium else regular)
    return ImageFont.load_default(size)


class Sheet:
    """Supersampled marks underneath, native-resolution text on top."""

    def __init__(self):
        self.marks = Image.new("RGB", (W * SS, H * SS), SURFACE)
        self.pen = ImageDraw.Draw(self.marks)
        self.texts = []

    def line(self, points, color, width=2.0):
        points = [(x * SS, y * SS) for x, y in points]
        self.pen.line(points, fill=color, width=round(width * SS), joint="curve")
        r = width * SS / 2
        if width >= 2:
            for x, y in (points[0], points[-1]):
                self.pen.ellipse((x - r, y - r, x + r, y + r), fill=color)

    def dashes(self, x0, y0, x1, y1, color, width=1.5, on=6, off=4):
        length = max(abs(x1 - x0), abs(y1 - y0))
        at = 0.0
        while at < length:
            a, b = at / length, min(at + on, length) / length
            ends = [(x0 + (x1 - x0) * k, y0 + (y1 - y0) * k) for k in (a, b)]
            self.line(ends, color, width)
            at += on + off

    def dot(self, x, y, color, r=2.0, ring=0.0):
        for radius, fill in ((r + ring, SURFACE), (r, color)):
            box = [(v + d * radius) * SS for v, d in ((x, -1), (y, -1), (x, 1), (y, 1))]
            self.pen.ellipse(box, fill=fill)

    def text(self, x, y, value, size=12, color=SOFT, anchor="l", medium=False):
        """`a_{2}` and `10^{-9}` set sub- and superscripts. y is the baseline."""
        self.texts.append((x, y, value, size, color, anchor, medium))

    def save(self, path):
        image = self.marks.resize((W, H), Image.LANCZOS)
        draw = ImageDraw.Draw(image)
        for x, y, value, size, color, anchor, medium in self.texts:
            runs = []
            for part in re.split(r"([_^]\{[^}]*\})", value):
                if part[:2] in ("_{", "^{"):
                    small = font(max(9, round(size * 0.72)), medium)
                    runs.append((part[2:-1], small, size * (0.18 if part[0] == "_" else -0.36)))
                elif part:
                    runs.append((part, font(size, medium), 0))
            width = sum(draw.textlength(t, font=f) for t, f, _ in runs)
            x -= {"l": 0, "m": width / 2, "r": width}[anchor]
            for part, face, shift in runs:
                draw.text((x, y + shift), part, font=face, fill=color, anchor="ls")
                x += draw.textlength(part, font=face)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, optimize=True)


class Plot:
    """One pair of axes. A second measure always gets its own Plot."""

    def __init__(self, sheet, box, xlim, ylim, xticks, yticks, label, xlabel=None, fmt="{:g}"):
        self.sheet, self.box, self.xlim, self.ylim = sheet, box, xlim, ylim
        x0, y0, x1, y1 = box
        sheet.text(x0, y0 - 11, label, 12, SOFT)
        for value in yticks:
            y = self.at(0, value)[1]
            sheet.line([(x0, y), (x1, y)], GRID, 1)
            sheet.text(x0 - 8, y + 4, fmt.format(value).replace("-", "−"), 11, MUTED, "r")
        sheet.line([(x0, y1), (x1, y1)], AXIS, 1)
        for value in xticks if xlabel else ():
            x = self.at(value, 0)[0]
            sheet.line([(x, y1), (x, y1 + 4)], AXIS, 1)
            sheet.text(x, y1 + 18, f"{value:g}", 11, MUTED, "m")
        if xlabel:
            sheet.text(x1, y1 + 34, xlabel, 11, MUTED, "r")

    def at(self, x, y):
        x0, y0, x1, y1 = self.box
        fx = (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0])
        fy = (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0])
        return x0 + fx * (x1 - x0), y1 - fy * (y1 - y0)

    def curve(self, samples, color):
        self.sheet.line([self.at(*s) for s in samples], color, 2)

    def dots(self, samples, color):
        for sample in samples:
            self.sheet.dot(*self.at(*sample), color)

    def marker(self, x, y, color):
        self.sheet.dot(*self.at(x, y), color, r=4.5, ring=2)

    def release(self, t):
        x = self.at(t, 0)[0]
        self.sheet.line([(x, self.box[1]), (x, self.box[3])], AXIS, 1)

    def note(self, x, y, value, dx=0, dy=0, anchor="l", color=INK, size=12):
        px, py = self.at(x, y)
        self.sheet.text(px + dx, py + dy, value, size, color, anchor)


def hermite(times, values, rates, steps=12):
    """Cubic through stored values with their stored time derivatives."""
    curve = []
    for i in range(len(times) - 1):
        h = times[i + 1] - times[i]
        for j in range(steps):
            u = j / steps
            a, b = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
            c, d = -2 * u**3 + 3 * u**2, u**3 - u**2
            y = a * values[i] + b * h * rates[i] + c * values[i + 1] + d * h * rates[i + 1]
            curve.append((times[i] + u * h, y))
    return [*curve, (times[-1], values[-1])]


def scientific(value, digits=2):
    mantissa, power = f"{value:.{digits}e}".split("e")
    return f"{mantissa} × 10^{{{str(int(power)).replace('-', '−')}}}"


def main():
    trace = json.loads((PHYSICS / "physics_trace.json").read_text())
    cert = json.loads((PHYSICS / "physics_cert.json").read_text())
    facts, checks, params = cert["summary"], cert["checks"], trace["params"]
    frames = trace["frames"]
    ms = [1000 * f["t_phys_s"] for f in frames]
    release, first = 1000 * facts["t_detach_phys_s"], facts["detach_frame"]
    attached = range(first)
    free = range(first, len(frames))

    sheet = Sheet()
    columns = [(70, 452), (548, 930), (1026, 1404)]
    heads = (
        ("Capillary–gravity detachment", "Gust load passes the pinning limit as the neck thins"),
        ("Elastic recoil and free fall", "The unloaded leaf springs up. The drop falls with drag."),
        ("Rayleigh–Lamb oscillation", "The freed drop rings at its two lowest surface modes"),
    )
    for (x0, x1), (title, subtitle) in zip(columns, heads):
        sheet.line([(x0 - 34, 30), (x1, 30)], AXIS, 1)
        sheet.text(x0 - 34, 58, title, 18, INK, medium=True)
        sheet.text(x0 - 34, 79, subtitle, 12, MUTED)

    # 1. Load against pinning. After release bond_eff describes the bare leaf,
    # so the curve ends at the certified rupture value.
    x0, x1 = columns[0]
    ticks, xlim = (0, 40, 80, 120), (0, 140)
    bond = [(ms[i], frames[i]["droplet"]["bond_eff"]) for i in attached]
    rupture, critical = facts["bond_number_detach"], facts["bond_number_critical"]
    load = Plot(
        sheet, (x0, 126, x1, 286), xlim, (0.2, 1.1), ticks, (0.2, 0.5, 0.8, 1.1), "Effective Bond number  Bo_{eff}"
    )
    load.release(release)
    y = load.at(0, critical)[1]
    sheet.dashes(x0, y, x1, y, SOFT)
    load.note(0, critical, f"Pinning limit  Bo_{{crit}} = {critical:.3f}", 2, -8, color=SOFT)
    load.curve([*bond, (release, rupture)], WATER)
    load.dots(bond, WATER)
    load.marker(release, rupture, WATER)
    load.note(release, rupture, f"{rupture:.3f} at {release:.1f} ms", -2, -15, "r")

    neck = [(ms[i], 1000 * frames[i]["droplet"]["neck_radius_m"]) for i in attached]
    onset = release - 1000 * facts["neck_duration_phys_s"]
    ratios = [r / (release - t) ** (2 / 3) for t, r in neck if t >= onset]
    scale = sum(ratios) / len(ratios)
    if max(ratios) - min(ratios) > 1e-9 * scale:
        raise ValueError("Stored neck radii no longer follow the 2/3 law")
    law = [(onset + (release - onset) * (1 - (1 - k / 60) ** 2), 0.0) for k in range(61)]
    law = [(t, scale * max(release - t, 0.0) ** (2 / 3)) for t, _ in law]
    thin = Plot(
        sheet, (x0, 336, x1, 476), xlim, (0, 1.5), ticks, (0, 0.5, 1, 1.5), "Neck radius, mm", "Physical time, ms"
    )
    thin.release(release)
    thin.curve([*(s for s in neck if s[0] < onset), *law], WATER)
    thin.dots(neck, WATER)
    thin.marker(release, 0, WATER)
    thin.note(84, 0.5, "r_{neck} = C (t_{p} − t)^{2/3}", 0, 19, "r")
    thin.note(84, 0.5, f"over the last {release - onset:.0f} ms", 0, 36, "r", MUTED, 11)

    # 2. Leaf and drop on separate scales, a shared clock and a shared origin:
    # the height each had at the instant of release.
    x0, x1 = columns[1]
    ticks, xlim = (0, 60, 120, 180, 240), (0, 240)
    tip = [1000 * f["leaf"]["tip_pos_m"][2] for f in frames]
    # mm per ms is numerically m/s, so stored velocities are already the slope.
    tip_curve = hermite(ms, tip, [f["leaf"]["tip_vel_mps"][2] for f in frames])
    datum = min(tip_curve, key=lambda s: abs(s[0] - release))[1]
    recoil = Plot(
        sheet, (x0, 126, x1, 286), xlim, (-1, 5), ticks, (-1, 0, 1, 2, 3, 4, 5), "Leaf tip height above release, mm"
    )
    recoil.release(release)
    recoil.curve([(t, z - datum) for t, z in tip_curve], LEAF)
    recoil.dots([(t, z - datum) for t, z in zip(ms, tip)], LEAF)
    peak = max(tip_curve, key=lambda s: s[1])
    recoil.marker(peak[0], peak[1] - datum, LEAF)
    recoil.note(peak[0], peak[1] - datum, f"+{facts['recoil_amplitude_mm']:.2f} mm recoil", 0, -13, "m")
    recoil.note(release, 5, f"Released at {release:.1f} ms, free by frame {first}", -7, 17, "r", SOFT, 11)

    body = [frames[i]["droplet"] for i in free]
    lead = ms[first] - release
    start = 1000 * body[0]["com_xyz_m"][2] - body[0]["vel_mps"][2] * lead
    start += 0.5e-3 * body[0]["acc_mps2"][2] * lead**2
    fall = [(ms[i], 1000 * d["com_xyz_m"][2] - start) for i, d in zip(free, body)]
    drop = Plot(
        sheet,
        (x0, 336, x1, 476),
        xlim,
        (-70, 0),
        ticks,
        (0, -20, -40, -60),
        "Drop centre height below release, mm",
        "Physical time, ms",
    )
    drop.release(release)
    fall_curve = hermite(
        [release, *(t for t, _ in fall)],
        [0.0, *(z for _, z in fall)],
        [body[0]["vel_mps"][2] - 1e-3 * lead * body[0]["acc_mps2"][2], *(d["vel_mps"][2] for d in body)],
    )
    last = 1000 * (facts["physical_duration_s"] - cert["fine_substeps"]["dt_phys_s"])
    ahead = last - fall[-1][0]
    end = fall[-1][1] + body[-1]["vel_mps"][2] * ahead + 0.5e-3 * body[-1]["acc_mps2"][2] * ahead**2
    if abs(-end - facts["drop_distance_mm"]) > 0.01:
        raise ValueError(f"Trace falls {-end:.3f} mm, certificate says {facts['drop_distance_mm']:.3f} mm")
    drop.curve([*fall_curve, (last, end)], WATER)
    drop.dots(fall, WATER)
    drop.marker(last, end, WATER)
    drop.note(last, end, f"{facts['drop_distance_mm']:.1f} mm fallen", -12, 8, "r")
    rate = round(1 / cert["fine_substeps"]["dt_phys_s"])
    drop.note(8, -40, "Gravity and Schiller–Naumann drag,", 0, 16, color=SOFT, size=11)
    drop.note(8, -40, f"integrated at {rate:,} steps per second", 0, 31, color=SOFT, size=11)

    # 3. Curves are the certified frequency and damping. 72 frames alone give
    # the octupole under five samples a cycle, too few to join with a line.
    x0, x1 = columns[2]
    ring = Plot(
        sheet,
        (x0, 150, x1, 336),
        (release, 240),
        (-0.16, 0.16),
        (140, 160, 180, 200, 220, 240),
        (-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15),
        "",
        "Physical time, ms",
        "{:.2f}",
    )
    modes = (
        ("mode_a3", "initial_a3", "rayleigh_f3_hz", "gamma3_per_s", OCTUPOLE, "a_{3} octupole"),
        ("mode_a2", "initial_a2", "rayleigh_f2_hz", "gamma2_per_s", WATER, "a_{2} quadrupole"),
    )
    for stored, amplitude, f_key, g_key, color, _ in modes:
        a0, hz, gamma = params[amplitude], facts[f_key], facts[g_key]
        wave = lambda t: a0 * exp(-gamma * t / 1000) * cos(2 * pi * hz * t / 1000)
        samples = [(ms[i], frames[i]["droplet"][stored]) for i in free]
        if max(abs(a - wave(t - release)) for t, a in samples) > 1e-6:
            raise ValueError(f"{stored} departs from its analytic curve")
        ring.curve([(release + k * (240 - release) / 400, wave(k * (240 - release) / 400)) for k in range(401)], color)
        ring.dots(samples, color)
    sheet.text(x0, 115, "Amplitude / radius", 12, SOFT)
    for x, (_, _, f_key, _, color, name) in zip((x0, x0 + 186), reversed(modes)):
        sheet.line([(x, 132), (x + 16, 132)], color, 2)
        sheet.text(x + 23, 136, f"{name}, {facts[f_key]:.1f} Hz", 12, SOFT)

    passed = sum(c["passed"] for c in checks.values())
    if not cert["all_passed"]:
        raise ValueError("Certificate has failing checks, refusing to draw a badge")
    x0 -= 34
    sheet.line([(x0, 396), (x1, 396)], AXIS, 1)
    sheet.text(x0, 434, f"{passed}/{len(checks)}", 28, INK, medium=True)
    sheet.text(x0, 453, "checks passed", 12, SOFT)
    rows = (
        ("Young–Laplace residual", scientific(checks["young_laplace_dimensionless"]["value"])),
        ("Newton + drag error", scientific(checks["hero_newton_error_mps2"]["value"]) + " m/s^{2}"),
        ("Volume error", scientific(checks["volume_partition_relative"]["value"])),
    )
    for i, (name, value) in enumerate(rows):
        y = 424 + 25 * i
        sheet.text(x0 + 136, y, name, 12, SOFT)
        sheet.text(x1, y, value, 13, INK, "r", medium=True)
    sheet.text(x0, 510, "Dots are the 72 stored frames. Lines join them or follow the closed form.", 11, MUTED)

    sheet.save(OUT)
    print(f"Wrote {OUT.relative_to(ROOT)} ({W}x{H}), {passed}/{len(checks)} checks")


if __name__ == "__main__":
    main()
