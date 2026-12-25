"""Drive all five studies of the showcase in headless Chrome and check that everything works.

That includes every picture and clip being shown whole and in its own proportions on desktop,
tablet and phone, and the hero cameras of Studies 03, 04 and 05 never making their subject drift
backward.

python3 verify/verify_showcase.py                  # strict, run after the render batch
python3 verify/verify_showcase.py --allow-pending  # tolerate media still being rendered
python3 verify/verify_showcase.py --only 05        # only the parts named like this
python3 verify/verify_showcase.py --no-gpu         # leave the GPU to a render in progress
python3 verify/verify_showcase.py --sync           # refresh the code and data in the page

Uses the installed Google Chrome, because Playwright's own Chromium cannot decode
H.264. Screenshots go to verify/renders/showcase_check/.
"""

import argparse
import ast
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from math import prod
from pathlib import Path
import re
import sys
from threading import Thread
from time import perf_counter

import numpy as np

from generate_physics_chart import hermite

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r'(<script type="application/json" id="world">)(.*?)(</script>)', re.S)

# (function or class, summary, first line, last line, {phase: [(first, last), ...]}).
# Lines are found by their text, so an excerpt follows its code when the file changes.
WHOLE = [(None, None)]
VOTIVE_EXCERPTS = {
    "physics/solver.py": [
        (
            "_beam",
            "Wind, added mass and the release test",
            "def wind(t):",
            "y = _rk4(rhs, t, y, dt)",
            {
                0: [("def wind(t):", ")")],
                1: [("def wind(t):", ")")],  # the gust peaks at 113 ms, as the neck thins
                2: [("if released is None and mass", "a = rhs(t, y)[2:4]")],
            },
        ),
        (
            "_bulb",
            "Young–Laplace shape of the hanging drop",
            None,
            "return x * b, h * b",
            {phase: [("def rhs(u, state):", "return np.array([dx")] for phase in (0, 1)},
        ),
        (
            "_pendants",
            "Neck thinning towards pinch-off",
            "span = 3.2 * tau",
            "return top * (1 - np.cos(angle))",
            {1: [("lead = np.clip", "rn = 0.52")]},
        ),
        ("_drag", "Gravity and Schiller–Naumann drag", None, None, {2: [(None, None)], 3: [(None, None)]}),
        (
            "_modes",
            "Rayleigh–Lamb ringing after release",
            None,
            None,
            {2: [("freq = ", "amp = ")], 3: [("freq = ", "amp = ")]},
        ),
    ],
    "geometry/leaf.py": [
        ("_width", "Outline of the blade", None, None, {}),
        ("_venation", "Midrib, lateral veins and network", None, None, {}),
        ("_deform", "The solved midrib bends the mesh", None, None, {}),
    ],
    "geometry/droplet.py": [
        ("_pendant", "Attached drop, neck and collar", None, None, {0: [(None, None)], 1: [(None, None)]}),
        ("_free_surface", "Freed drop, ringing", None, None, {2: [(None, None)], 3: [(None, None)]}),
        ("_residual", "Bead left on the leaf", None, None, {2: [(None, None)], 3: [(None, None)]}),
        ("_surfaces", "Which surface to draw", None, None, {}),
    ],
    "materials/shaders.py": [
        ("leaf_material", "Backlit lamina", "mat, g = material(name)", 'leaf = g.add("MixShader"', {}),
        ("water_material", "Refractive water, IOR 1.333", None, 'body = g.add("BsdfPrincipled"', {}),
        ("_clear_shadows", "Light through a refractive body", None, None, {}),
    ],
    "lighting/rig.py": [
        ("film_rig", "Sun, mist shafts and rim strips", None, "graze.visible_transmission", {}),
        ("canopy", "The forest the drop refracts", None, None, {}),
    ],
}
SCARF_EXCERPTS = {
    "physics/solver.py": [
        (
            "_simulate",
            "One step for every node, with none held fixed",
            'x, v = fine["x"][k]',
            'fine["v"][k + 1]',
            {
                0: [("aero = mass", "free = ")],
                1: [("aero = mass", "free = "), ("# Cold start", "q, restore")],
                2: [("aero = mass", "free = ")],
            },
        ),
        ("_aero", "Normal pressure and yarn drag", None, None, {0: WHOLE, 2: WHOLE}),
        ("wind_field", "Gusts and eddies that switch on after the catch", "x, y, z =", None, {2: WHOLE}),
        ("collider_sdf", "Signed clearance to horn and mounting", None, None, {1: WHOLE, 2: WHOLE}),
        ("_horn", "Nearest point on the swept horn", None, None, {1: WHOLE, 2: [("centers, r", "return")]}),
        ("_Yarn", "Every strand's length, solved at once", "def project", None, {1: WHOLE, 2: WHOLE}),
        (
            "_project",
            "Signorini–Coulomb return map",
            "# Remove the previous contact",
            "impulse.reshape(-1, 3)[idx] = c",
            {1: WHOLE, 2: WHOLE},
        ),
    ],
    "geometry/scarf.py": [
        (
            "_surface",
            "Solver grid to smooth cloth, clear of the horn",
            None,
            None,
            {phase: [("near = ", "positions[near] +=")] for phase in (1, 2)},
        ),
        (
            "_tassels",
            "Fringe that curls along the relative wind",
            "state = frame",
            "line = np.concatenate",
            {phase: [("draft = ", "flow = ")] for phase in (0, 1, 2)},
        ),
        (
            "update_scarf_system",
            "New vertex positions every frame, never a new mesh",
            None,
            None,
            {0: WHOLE, 1: WHOLE, 2: WHOLE},
        ),
    ],
    "geometry/horn.py": [
        (
            "_horn",
            "Growth rings cut into the contact surface",
            "phase = (",
            "xyz = center",
            {phase: [("# Every vertex belongs", "radius = outer")] for phase in (1, 2)},
        ),
        ("_collar", "Bronze flanges and eight studs", "z, r = ", "xyz = np.stack", {}),
        ("_cedar", "Hewn cedar with split grain", None, None, {}),
    ],
    "materials/shaders.py": [
        (
            "cloth_material",
            "Plain weave, contact sheen and backlight",
            "# Plain weave",
            None,
            {
                phase: [("# The sheet is tightest", 'gloss = g.math("MULTIPLY_ADD", pressed'), ("# Yarns part", "open_weave")]
                for phase in (1, 2)
            },
        ),
        ("_one_layer", "Sun straight through a single ply", None, None, {}),
        ("horn_material", "Umber grooves and worn ochre crests", "# Growth fibre", "body = g.mix(g.times(g.span(s", {}),
    ],
    "materials/textiles.py": [
        ("_tied_warp", "Why ikat feathers along the warp", None, None, {}),
        ("ikat", "Ogee medallions for Alpine Dusk", None, None, {}),
        ("chainmail", "4-in-1 links with open alpha for edit 05", None, None, {}),
    ],
    "lighting/rig.py": [
        ("film_rig", "Low sun, rim, bounce and alpenglow", None, '_link("Ranges"', {}),
        ("sky", "Mie halo that dissolves the sun's edge", "# Mie scattering", "base = g.mix(1.0", {}),
    ],
}
CELADON_EXCERPTS = {
    "physics/solver.py": [
        (
            "drift",
            "Ballistic flight and torque-free spin",
            "# Before contact",
            "return _norm(residual)",
            {
                0: [("first = 1", "self.v[first:, 2] -=")],
                2: [("first = 1", "self.v[first:, 2] -="), ("start = _mv", "end = start")],
            },
        ),
        (
            "excite",
            "A strike sends stress to every bond",
            "p = self.p",
            "self.available +=",
            {1: [("delay = path", "stress = 6")]},
        ),
        ("_Wave", "Bonds snap when stress passes the limit", "def advance", "return np.flatnonzero", {1: WHOLE}),
        (
            "split",
            "A crack divides a body and keeps its momentum",
            "before = self.momentum()",
            "inherited = self.momentum()",
            {1: [("r = self.rest", "self.v = self.v[parent]")]},
        ),
        (
            "contacts",
            "Shard against shard, through nested spheres",
            "x = _mv(rot[self.ids]",
            "i, j = i[valid]",
            {2: [("while len(i)", "i, j = i[valid]")]},
        ),
        (
            "_contact",
            "No contact may return more work than it takes",
            "# Simultaneous restitution",
            "final = initial + scale",
            {2: WHOLE, 3: WHOLE},
        ),
        (
            "_pgs",
            "One-way contact and a Coulomb friction disk",
            "n, t, s = impulse",
            "impulse[:] = normal",
            {1: WHOLE, 2: WHOLE, 3: WHOLE},
        ),
        (
            "_simulate",
            "The end of every substep",
            "# Split positional",
            "free.update",
            {1: [("if wave.pulses", "free.update")], 3: [("# Split positional", "bodies.x[:, 2] -=")]},
        ),
    ],
    "geometry/vessel.py": [
        ("build_vessel_shards", "Glaze outside, raw clay on every cut", "for k, s in enumerate", "shards.append", {}),
        (
            "update_vessel_shards",
            "The trace moves 42 rigid meshes",
            None,
            None,
            {1: WHOLE, 2: WHOLE, 3: WHOLE},
        ),
    ],
    "geometry/impactor.py": [
        ("_sphere", "One seamless sphere", None, None, {}),
        ("_chips", "Angular chips in a single mesh", None, None, {}),
        (
            "update_impactor",
            "Sphere and chips follow the trace",
            None,
            None,
            {0: [("pose(impactor", "pose(impactor")]}
            | {phase: [("pose(impactor", "pose(impactor"), ("centers = ", "points[:count]")] for phase in (1, 2, 3)},
        ),
    ],
    "materials/shaders.py": [
        (
            "glaze_material",
            "Jade glaze, pooled between the petals",
            "rest, up, crest =",
            "glaze = g.mix(g.times(net, crackle)",
            {},
        ),
        (
            "bisque_material",
            "Raw clay under the glaze",
            "grain = g.noise(where, 55.0",
            "g.surface(",
            {phase: [("grain = ", "body = g.mix(0.60")] for phase in (1, 2, 3)},
        ),
        ("metal_material", "Brass, brushed and worn by hand", 'where = g.add("TexCoord"', "normal = g.bump(lines", {}),
        ("stone_material", "Water lying on slate", "# Water fills", '"Coat Normal"', {}),
        ("_sealed", "Glass edits hide a break until its bond snaps", None, None, {}),
    ],
    "lighting/rig.py": [
        ("film_rig", "Skylight, two strips and a silk", None, 'softbox(ctx, "Lens_Silk"', {}),
        ("_wall", "A pool of light on the gallery wall", None, "light = g.shift(look.wall", {}),
        ("window", "Church-window sun, for edit 05", "path = towards(", "g.surface(", {}),
    ],
    "stages.py": [
        ("_seams", "Teal ink along every Voronoi cut", None, None, {}),
        ("_metric", "A 5 cm grid on the slate", None, None, {}),
        ("_clay", "Matte clay, with ink that never shades", None, None, {}),
        ("apply_stage", "One built world, three passes", None, None, {}),
    ],
}
EVERY = (0, 1, 2)
SCARAB_EXCERPTS = {
    "physics/solver.py": [
        ("terrain_height", "A 6 mm rise over 12 mm of slate", None, None, {1: WHOLE}),
        ("_schedule", "Two tripods take turns, a quarter second each", None, None, {phase: WHOLE for phase in EVERY}),
        (
            "drive",
            "The pace the gait asks for: set off, hold, brake",
            None,
            None,
            {0: [("u = t", "return (PITCH")], 2: [("u = t", ")")]},
        ),
        (
            "torques",
            "Tilt with the ground, swing three feet, share the load",
            "heights = HEIGHT",
            "return np.clip(effort",
            {
                phase: [("path = self.takeoff", "path[:, 0] +="), ("path[:, 2] += 0.0102", "target[swing]")]
                for phase in (0, 2)
            }
            | {1: [("heights = HEIGHT", "desired = "), ("path = self.takeoff", "target[swing]")]},
        ),
        ("_contacts", "Where each pad meets the slate", None, None, {1: [("if np.any", "n = terrain_normal(x - PAD")]}),
        (
            "_contact_solve",
            "The Delassus operator: a push on one foot, felt at them all",
            None,
            None,
            {phase: [("J = local", "vfree +=")] for phase in EVERY},
        ),
        (
            "_pgs",
            "One-way contact inside a round Coulomb cone",
            None,
            None,
            {phase: [("speed = G[sl]", "trial[:] = n")] for phase in EVERY},
        ),
        (
            "_simulate",
            "Eighteen joints are driven. The first six entries, the body, stay zero",
            "point, gap, basis",
            "state = _drift",
            {phase: [("act = np.zeros", "after, kicks")] for phase in EVERY},
        ),
        ("_Tree", "One mass matrix for 19 linked bodies", "# CRBA.", "self.M = M", {}),
        ("_cantilever", "Antennae that ride along as damped springs", None, None, {}),
    ],
    "geometry/scarab.py": [
        ("_elytra", "Paired wing cases with carved ribs", None, None, {}),
        ("_horn", "A keeled horn that forks at the tip", None, None, {}),
        ("_tibia", "Toothed shin, claws and foot pad", None, None, {}),
        ("_carapace", "One skin, joined before it is meshed", None, None, {}),
        ("build_scarab_rig_si", "Each pad is the solver's own contact sphere", "# Project the exposed", "verts[mask] =", {}),
        ("update_scarab", "The trace moves 21 rigid parts", None, None, {phase: WHOLE for phase in EVERY}),
    ],
    "materials/shaders.py": [
        ("_ribs", "Paint that follows the ribs the sculpt carved", None, None, {}),
        ("chitin_material", "Emerald from a film of wax, not from paint", "cloud = g.noise", "shell = g.add(", {}),
        ("slate_material", "Water lies in the hollows and drains off the rise", "# Water lies", '"Coat Normal"', {}),
        ("brass_material", "Brushed, aged and engine-turned, for edit 02", "brush = g.noise", "tone = g.mix(g.span(seam", {}),
        ("lacquer_material", "Gold dust that thins away from each joint, for edit 03", "# The sprinkled", "sprinkle = ", {}),
        ("_hoar", "Frost takes the edges first, for edit 04", None, None, {}),
        ("porcelain_material", "Cobalt lines and gold-mended breaks, for edit 05", "# One brush line", "mended = g.times", {}),
    ],
    "camera/rig.py": [
        ("hero_truck", "One dolly move, always slower than the beetle", None, None, {phase: WHOLE for phase in EVERY}),
        ("_ease", "Gentle at both ends of the move", None, None, {0: WHOLE, 2: WHOLE}),
        (
            "camera_poses",
            "Focus rides on the certified body",
            None,
            None,
            {phase: [("eyes[:, 0] += hero_truck", "return eyes, (eyes")] for phase in EVERY},
        ),
        ("project", "The lens as plain arithmetic, so framing can be tested", None, None, {}),
    ],
    "stages.py": [
        ("_show_loads", "Certified foot loads, handed to the Scene pass", None, None, {phase: WHOLE for phase in EVERY}),
        ("_footing", "A disc under each loaded foot, a triangle between them", None, None, {phase: WHOLE for phase in EVERY}),
        ("_gauge", "Amber climbs each shin with its load", None, None, {phase: WHOLE for phase in EVERY}),
        ("_brackets", "Gold lines where the 6 mm rise starts and ends", None, None, {}),
        ("apply_stage", "One built world, three passes", None, None, {}),
    ],
}
ALWAYS = (0, 1, 2, 3)
FLUME_EXCERPTS = {
    "physics/solver.py": [
        ("sluice_gate_z", "The gate rises 48 mm in 34 ms, then stays up", None, None, {0: WHOLE, 1: WHOLE}),
        ("_fill", "Two columns of water, one with a buoy already in it", None, None, {0: WHOLE}),
        (
            "forces",
            "Crowding sets the pressure, and pressure pushes water and buoy apart",
            "wall, normal, drag = ",
            "return force, transport",
            {
                0: [("rho = (", "pr = pressure")],
                1: [("rho = (", "pr = pressure"), ("pf = coeff", ")")],
                2: [("rel = self.v", "pair = m * psi"), ("fluid = np.stack", "force = ff")],
                3: [("rel = self.v", "pair = m * psi"), ("fluid = np.stack", "force = ff")],
            },
        ),
        (
            "_simulate",
            "Whatever the buoy does to the water, the water does to the buoy",
            "F = body.sum(1)",
            "couple = np.linalg.norm",
            {0: [("F = body", "acc = gravity")]} | {phase: WHOLE for phase in (2, 3)},
        ),
        ("_advance", "The buoy turns freely, one small rotation at a time", None, None, {2: WHOLE, 3: WHOLE}),
        (
            "walls",
            "Glass and gate, as a mirror image of the water",
            "a = np.abs(x - GATE)",
            "return k * self.R",
            {1: [("a = np.abs", "r = np.sqrt")], 3: WHOLE},
        ),
        ("_mass", "A heavy shoe on a light hull, which is what rights it", None, None, {3: WHOLE}),
        ("_pairs", "Each pair of neighbors is listed once, so no push goes unanswered", None, None, {}),
        ("_contact", "A stop at the glass and the bed. This run never needs it", None, None, {}),
    ],
    "geometry/fluid.py": [
        (
            "_field",
            "Particles to one smooth skin, trimmed clear of glass, gate and hull",
            "# The last submerged ring",
            "return field",
            {phase: WHOLE for phase in ALWAYS},
        ),
        ("_loops", "Marching cubes that cannot leave a hole", None, None, {}),
        ("_smooth", "Smoothed, with the lost volume put back", "target = _volume", "return v", {}),
        (
            "reconstruct",
            "Speed, vorticity and crests, read off the particles",
            "speed = np.linalg.norm",
            'fields["rest"]',
            {phase: WHOLE for phase in (1, 2, 3)},
        ),
    ],
    "geometry/buoy.py": [
        ("_clinker", "Cedar boards, each lapped over the one below", None, "courses(0.70, 5.30)", {}),
        ("_belt", "A turned collar held by 48 rivets", "# Turn one domed rivet", None, {}),
        ("build_buoy", "Eight prism steps for the lamp", "# Fresnel prism steps", "lens.turn", {}),
        ("update_buoy", "The trace moves three rigid parts", None, None, {phase: WHOLE for phase in ALWAYS}),
    ],
    "materials/shaders.py": [
        ("_absorb", "Deeper water is darker, by the length of each ray", None, None, {}),
        (
            "liquid_material",
            "Foam and glow placed by the solver's speed and vorticity",
            "if foam:",
            'mat.cycles.emission_sampling = "NONE"',
            {phase: [("# Bubbles ride", "froth = g.times")] for phase in (1, 2)},
        ),
        ("_caustics", "Bright threads that drift in physical time", None, None, {}),
        ("timber_material", "Every board sawn from another part of the tree", "strake = g.math", "tone = g.gain(tone, g.span(luck", {}),
        ("mercury_material", "A mirror kept as flat as the glass it leans on", "# Metal pressed", 'normal = g.add("VectorMath"', {}),
        ("_hoar", "Frost takes the edges first, for edit 05", None, None, {}),
    ],
    "lighting/rig.py": [
        ("film_rig", "Skylight, sun, rim and one lamp in the lantern", None, "_mist(ctx, look)", {}),
        ("lantern", "A lamp that rides with the buoy", None, None, {phase: WHOLE for phase in ALWAYS}),
        ("_screen", "A lit screen for mercury to mirror", None, None, {}),
        ("_mist", "Cold air behind the tank, for edit 05", None, None, {}),
    ],
    "stages.py": [
        (
            "_still_waterline",
            "The level at which still water would carry the buoy",
            None,
            None,
            {phase: [("def follow", "ctx.scene[LEVEL]")] for phase in ALWAYS},
        ),
        ("_particle", "Every certified particle, colored by its speed", None, None, {phase: WHOLE for phase in ALWAYS}),
        ("_shell", "The water's surface as its own wire", None, None, {phase: WHOLE for phase in ALWAYS}),
        ("apply_stage", "One built world, three passes", None, None, {}),
    ],
}


def _find(lines, text, start, stop):
    for number in range(start, stop + 1):
        if lines[number - 1].strip().startswith(text):
            return number
    raise ValueError(f"No line starts with {text!r} between {start} and {stop}")


def excerpts(world, path, wanted):
    source = (world / path).read_text()
    lines = source.splitlines()
    named = (ast.FunctionDef, ast.ClassDef)
    spans = {n.name: (n.lineno, n.end_lineno) for n in ast.walk(ast.parse(source)) if isinstance(n, named)}
    parts = []
    for name, about, first, last, live in wanted:
        lo, hi = spans[name]
        start = _find(lines, first, lo, hi) if first else lo
        stop = _find(lines, last, start, hi) if last else hi
        marks = {}
        for phase, ranges in live.items():
            marks[str(phase)] = []
            for a, b in ranges:
                top = _find(lines, a, start, stop) if a else start
                marks[str(phase)].append([top, _find(lines, b, top, stop) if b else stop])
        code = "\n".join(lines[start - 1 : stop])
        parts.append({"name": name, "about": about, "first": start, "code": code, "live": marks})
    return parts


def _srgb(linear):
    channels = (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in linear)
    return "#" + "".join(f"{round(255 * min(c, 1.0)):02x}" for c in channels)


def votive_trace(world, frames, cert):
    """Phase starts and the three gauges of Study 01."""
    names = ("pendant_slide", "neck_elongation", "pinch_recoil_fall", "bokeh_descent")
    tips = [1000 * f["leaf"]["tip_pos_m"][2] for f in frames]
    path = hermite([1000 * f["t_phys_s"] for f in frames], tips, [f["leaf"]["tip_vel_mps"][2] for f in frames])
    release = 1000 * cert["summary"]["t_detach_phys_s"]
    datum = min(path, key=lambda s: abs(s[0] - release))[1]
    return [next(f["frame"] for f in frames if f["phase"] == name) for name in names], {
        "neck": [round(1000 * f["droplet"]["neck_radius_m"], 3) for f in frames],
        "speed": [round(sum(v * v for v in f["droplet"]["vel_mps"]) ** 0.5, 2) for f in frames],
        "tip": [round(z - datum, 2) for z in tips],
    }


def scarf_trace(world, frames, cert):
    """Phase starts and the three gauges of Study 02.

    The trace calls only frame 25 the catch. The solver treats impact as lasting
    longer, and spends extra iterations on it, so the page uses that window.
    """
    source = (world / "physics" / "solver.py").read_text()
    window = float(re.search(r"impact = first is None or \(k - first\) \* dt < ([\d.]+)", source)[1])
    impact = cert["checks"]["impact_frame"]["value"] / cert["summary"]["fps"]
    settled = next(f["frame"] for f in frames if f["t"] - impact >= window)
    scarf = [f["scarf"] for f in frames]
    return [0, cert["summary"]["contact_start_frame"], settled], {
        "wrap": [round(s["wrap_angle_deg"], 1) for s in scarf],
        "strain": [round(100 * s["max_strain"], 2) for s in scarf],
        "force": [round(s["contact_normal_force_n"], 2) for s in scarf],
    }


@cache
def celadon_run():
    """What the committed trace leaves out. It stores poses, not speeds, so solve again."""
    folder = ROOT / "worlds" / "celadon_shatter" / "physics"
    kept, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # leave nothing behind in worlds/
    spec = importlib.util.spec_from_file_location("celadon_solver", folder / "solver.py")
    solver = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)
    sys.dont_write_bytecode = kept
    trace, fine = solver._simulate()
    if trace["frames"] != json.loads((folder / "physics_trace.json").read_text())["frames"]:
        raise ValueError("The solver no longer reproduces physics_trace.json")
    at = np.arange(trace["summary"]["n_frames"]) * trace["params"]["substeps_per_frame"]
    sphere, hit = fine["v"][:, -1], round(trace["summary"]["impact_time_s"] / fine["dt"])
    down = np.zeros(len(at), int)
    for i, shard in enumerate(fine["bowl"].shards):
        turn = solver._rotation(fine["q"][at, i])
        low = ((shard.vertices - shard.com) @ turn[:, 2].T).min(0) + fine["x"][at, i, 2]
        down += low <= 0.000035  # how close the solver itself calls contact
    return {
        "speed": [round(float(v), 2) for v in np.linalg.norm(sphere[at], axis=1)],
        "strike": float(sphere[hit, 0] - sphere[hit - 1, 0]),
        "down": down.tolist(),
        "sphere_mm": (1000 * (fine["x"][at, -1, 2] - trace["params"]["sphere_radius_m"])).tolist(),
    }


def celadon_trace(world, frames, cert):
    """Phase starts and the three gauges of Study 03."""
    names = ("approach", "fracture_wave", "debris_scatter", "slate_settle")
    reach = [max(np.hypot(*s["pos_m"][:2]) for s in f["shards"]) for f in frames]
    return [next(f["frame"] for f in frames if f["phase"] == name) for name in names], {
        "broken": [len(f["broken_bonds"]) for f in frames],
        "spread": [round(100 * float(r), 1) for r in reach],
        "speed": celadon_run()["speed"],
    }


LOADED_N = 0.02  # the certificate's own threshold for a foot that bears load


def scarab_trace(world, frames, cert):
    """Phase starts and the three gauges of Study 04."""
    x0, z0 = frames[0]["com_m"][0], frames[0]["body_com_m"][2]
    return [next(f["frame"] for f in frames if f["phase"] == name) for name in cert["checks"]["phases"]["value"]], {
        "travel": [round(1000 * (f["com_m"][0] - x0), 1) + 0.0 for f in frames],
        "climb": [round(1000 * (f["body_com_m"][2] - z0), 2) + 0.0 for f in frames],
        "feet": [sum(foot["normal_n"] > LOADED_N for foot in f["feet"]) for f in frames],
    }


def flume_trace(world, frames, cert):
    """Phase starts and the three gauges of Study 05. A positive pitch leans the lamp the way the wave runs."""
    (x0, _, z0), poses = frames[0]["pos_m"], [f["pos_m"] for f in frames]
    return [next(f["frame"] for f in frames if f["phase"] == name) for name in cert["checks"]["phases"]["value"]], {
        "heave": [round(1000 * (z - z0), 1) + 0.0 for _, _, z in poses],
        "surge": [round(1000 * (x - x0), 1) + 0.0 for x, _, _ in poses],
        "pitch": [round(f["pitch_deg"], 1) + 0.0 for f in frames],
    }


@dataclass(frozen=True)
class Study:
    """What the page says about one world, and where the evidence for it lives."""

    id: str
    number: str
    title: str
    folder: str  # of its media, inside showcase/media/
    shots: str  # prefix of its screenshots
    passes: tuple  # scene, materials and film clips
    edit_clips: tuple
    still: int  # frame of the stills and the wipe
    pins: dict  # frame: phase shown there
    clock: Callable  # frame: the study's own time scale, as the page words it
    camera: str  # a held-out camera for the command builder
    excerpts: dict
    trace: Callable
    claims: Callable  # (certificate cards, numbers in the prose)
    foreign: tuple  # words that may only appear while another study is showing
    presets: tuple = ()  # frames the command builder offers besides the pins
    counted: bool = True  # whether the edit ledger quotes counts to hold against the code
    film_code: str = "lighting/rig.py"  # the file that opens with the film pass
    offline: tuple = (2,)  # which edits to open from disk, without a server

    @property
    def world(self):
        return ROOT / "worlds" / self.id

    @property
    def cert(self):
        return json.loads((self.world / "physics" / "physics_cert.json").read_text())

    @property
    def clips(self):
        """Pass or edit id: clip, relative to showcase/media/."""
        edits = [e["id"] for e in page_data()[self.id]["edits"]]
        named = dict(zip(("scene", "materials", "film"), self.passes))
        named |= dict(zip(edits, (self.passes[2], *self.edit_clips)))
        return {name: self.folder + clip for name, clip in named.items()}


def power(value):
    mantissa, exponent = f"{value:.2e}".replace("-", "−").split("e")
    return f"{mantissa} × 10{exponent[0]}{int(exponent[1:])}"


def votive_claims(study, value, facts):
    cards = [
        power(value("young_laplace_dimensionless")),
        power(value("volume_partition_relative")),
        power(value("hero_newton_error_mps2")) + " m/s²",
    ]
    chart = [f"{facts['recoil_amplitude_mm']:.2f}", f"{facts['rayleigh_f2_hz']:.1f}", f"{facts['rayleigh_f3_hz']:.1f}"]
    return cards, {".proof": [f"{study.cert['fine_substeps']['count']:,}"], ".chart figcaption": chart}


def scarf_claims(study, value, facts):
    trace = json.loads((study.world / "physics" / "physics_trace.json").read_text())
    wrap, blown = f"{facts['max_wrap_angle_deg']:.1f}°", f"{value('frictionless_final_gap_m'):.2f} m"
    mu, grid = f"μ = {value('friction'):g}", (facts["nu"], facts["nv"])
    return [power(value("momentum_residual_n")) + " N", power(value("friction_excess_n")) + " N", wrap], {
        ".facts": [f"{facts['duration_s']:.2f} s", "{}×{}".format(*grid), mu],
        ".proof": [f"{facts['total_substeps']:,}", f"{grid[0] * grid[1]} ", mu, f"{value('phantom_force_n'):g} N", blown],
        ".chart figcaption": [
            f"{value('impact_frame'):.1f}",
            wrap,
            blown,
            f"{100 * facts['max_strain']:.2f}%",
            f"{facts['tail_flutter_amp_m']:.3f} m",
        ],
        ".three": [
            f"{trace['frames'][12]['scarf']['min_sdf_m']:.2f} m",
            f"{int(value('sustained_wrap_deg'))}°",
            f"{-1e9 * value('sdf_min_m'):.2f} nm",
        ],
    }


def celadon_claims(study, value, facts):
    trace, run = json.loads((study.world / "physics" / "physics_trace.json").read_text()), celadon_run()
    gauges, params = page_data()[study.id]["trace"], trace["params"]
    slow = re.search(r"v_scale=([\d.]+)", (study.world / "physics" / "verify_physics.py").read_text())[1]
    bonds, shards, steps = facts["n_bonds"], facts["n_shards"], f"{facts['total_substeps']:,}"
    reach, limit = f"{100 * facts['scatter_radius_m']:.1f} cm", f"{params['sigma_crit_pa'] / 1e6:g} MPa"
    wave = [f["frame"] for f in trace["frames"] if 0 < len(f["broken_bonds"])]
    whole = next(f["frame"] for f in trace["frames"] if len(f["broken_bonds"]) == bonds)
    cards = [
        power(value("partition_relative_error")),
        power(value("fracture_linear_error_ns")) + " N·s",
        f"{value('control_broken_bonds')} / {bonds}",
    ]
    return cards, {
        ".facts": [f"{facts['duration_phys_s']:.2f} s", f"{facts['time_scale']:g}×", f"{shards} watertight"],
        ".proof": [steps, f"{shards} Voronoi", f"{value('split_events')} fracture splits", f"{slow}×"],
        ".scope": [
            f"{shards} Voronoi",
            f"{bonds} cohesive",
            f"{params['crack_front_mps']:g} m/s",
            f"frames {wave[0]} to {whole}",
        ],
        ".chart figcaption": [
            f"all {bonds} bonds",
            f"{1000 * (facts['fracture_last_s'] - facts['fracture_first_s']):.1f} ms",
            f"{value('control_peak_pa') / 1e6:.1f} MPa",
            limit,
            f"{-facts['sphere_delta_vx_mps']:.2f} m/s",
            f"{-run['strike']:.2f} of it",
            reach,
        ],
        ".three": [
            f"{gauges['broken'][17]} of {bonds}",
            steps,
            power(value("min_shard_z_m")) + " m",
            f"{run['down'][56]} shards",
            f"{run['sphere_mm'][56]:.1f} mm",
            f"{gauges['spread'][56]:.1f} cm",
            reach,
            f"{value('midair_shard_contacts')} contacts",
        ],
    }


def overlap_tests(script, counted, insists):
    """How many mesh pairs a Blender audit tests. It fails unless it ran them all and none overlap."""
    source = (ROOT / "verify" / script).read_text()
    groups = re.search(re.escape(counted) + r" == \[([^\]]+)\]", source)[1]
    if insists not in source:
        raise ValueError(f"{script} no longer insists on zero overlaps")
    return sum(prod(map(int, group.split("*"))) for group in groups.split(","))


def scarab_claims(study, value, facts):
    trace, ice = json.loads((study.world / "physics" / "physics_trace.json").read_text()), study.cert["ablation"]
    feet = {f["leg"]: f for f in trace["frames"][study.still]["feet"]}
    root, slip = f"{value('max_root_force_n'):.1f} N", f"{1000 * value('max_stance_slip_m'):.3f} mm"
    share, tests = f"{100 * value('ice_travel_ratio'):.2f}%", f"{overlap_tests('verify_scarab_geometry.py', 'assert tests.tolist()', 'assert not overlaps.any()'):,}"
    steps, count = f"{facts['total_substeps']:,}", len(study.cert["checks"])
    mu, slick = f"μ = {facts['mu']:g}", f"μ = {ice['mu']:g}"
    walked, slid = f"{1000 * facts['travel_m']:.1f} mm", f"{1000 * ice['travel_m']:.2f} mm"
    lifted = {f"{1000 * feet[leg]['clearance_m']:.1f} mm" for leg in ("ML", "FR", "RR")}
    if value("max_root_torque_nm") or len(lifted) != 1:
        raise ValueError("Study 04 prose needs a zero root torque and three feet at one height in the still")
    return [root, slip, share], {
        ".facts": [
            f"{count}/{count} checks",
            f"{facts['dof']} DOF · {facts['n_links']} links",
            f"{root} root wrench",
            f"{slip} max slip",
            f"0 / {tests} BVH overlaps",
            f"{share} ice ablation",
        ],
        ".proof": [steps, walked, slick],
        ".scope": [
            f"{facts['n_links']} rigid links",
            f"{facts['dof']} degrees of freedom",
            f"{facts['dof'] - 6} driven joints",
            steps,
            f"{mu}.",
            f"{root} and 0.0 N·m",
            slick,
            slid,
            f"{ice['slip_ratio']:.1f} times",
            f"{tests} pair tests",
            f"all {facts['n_frames']} frames",
        ],
        ".chart figcaption": [
            walked,
            f"{1000 * facts['body_climb_m']:.2f} mm",
            f"{1000 * ice['peak_advance_m']:.1f} mm",
            slid,
            f"{value('alternating_landed_tripods')} times",
            f"{facts['mass_kg'] * facts['g']:.3f} N",
            f"{1000 * value('max_joint_torque_nm'):.2f} mN·m",
            f"{1000 * trace['params']['tau_max']:g} allowed",
            power(value("max_eom_residual")),
        ],
        ".three": [
            *lifted,
            steps,
            power(-value("min_foot_clearance_m")) + " m",
            f"{feet['MR']['normal_n']:.2f} N",
            f"{feet['FL']['normal_n']:.2f} N",
            f"{feet['RL']['normal_n']:.2f} N",
        ],
    }


def flume_claims(study, value, facts):
    trace = json.loads((study.world / "physics" / "physics_trace.json").read_text())
    stone, held = study.cert["ablation_dense_sink"], study.cert["ablation_heavy_twoway"]
    params, buoy, frames, still = trace["params"], trace["buoy"], trace["frames"], trace["frames"][study.still]
    audit = 'assert [g["tests"] for g in audit.values()]'
    tests = f"{overlap_tests('verify_flume_geometry.py', audit, 'assert count == 0'):,}"
    count, steps, mm = len(study.cert["checks"]), f"{facts['total_substeps']:,}", lambda metres: f"{1000 * metres:.1f} mm"
    answer, solve = power(value("max_fb_n")) + " N", f"{facts['solve_s']:.2f} s"
    energy = f"{100 * held['relative_mean_ke_change']:+.1f}%".replace("-", "−")
    kept, density = f"{100 * value('dense_heave_ratio'):.1f}%", f"{100 * value('mean_interior_density_deviation'):.2f}%"
    heave, surge, pitch = mm(facts["heave_m"]), mm(facts["surge_m"]), f"{facts['peak_pitch_deg']:.1f}°"
    fluid, skin, gap = f"{facts['n_fluid']:,}", str(facts["n_boundary"]), f"{1000 * facts['min_wall_clearance_m']:.2f} mm"
    heavy, factor = f"{stone['rho_buoy']:,.0f} kg/m³", f"{held['mass_factor']} times"
    region = f"x > {1000 * float(re.match(r'x > ([\d.]+) m, f20..f60', held['region'])[1]):g} mm"
    thick = f"{params['nu'] / 1e-6:g} times"  # water at 20 °C has a kinematic viscosity of 1e-6 m²/s
    borne = still["fluid_force_n"][2] / (buoy["mass_kg"] * params["g"])
    if value("free_float_wall_impulse_ns") or not held["pinned"] or still["min_wall_clearance_m"] > 0.012:
        raise ValueError("Study 05 prose needs a buoy that never touches the glass, and one held perfectly still")
    return [answer, energy, kept], {
        ".facts": [
            f"{count}/{count} checks",
            f"{fluid} + {skin} particles",
            f"{answer} third-law residual",
            f"{density} density error",
            f"0 / {tests} BVH overlaps",
            f"{solve} in pure NumPy",
        ],
        ".proof": [steps, factor, heavy],
        ".scope": [
            f"All {count}/{count} checks",
            f"{fluid} particles",
            f"{skin} more",
            solve,
            f"{steps} substeps",
            answer,
            f"{density} on average",
            f"+{heave}",
            f"+{surge}",
            pitch,
            heavy,
            f"{kept} of the heave",
            factor,
            f"{energy}",
            f"0 overlaps in {tests} tests",
            f"all {params['n_frames']} frames",
            f"{1000 * params['d_p']:.2f} mm apart",
            f"{thick} that of water",
        ],
        ".chart figcaption": [
            heave,
            f"{1000 * stone['final_keel_z_m']:.1f} mm",
            region,
            energy.removeprefix("−"),
            f"{max(f['pitch_deg'] for f in frames):.1f}°",
            pitch,
            gap,
            f"{1000 * value('bore_crest_m'):.1f} mm",
            f"{1000 * facts['bore_crest_m']:.1f} mm",
        ],
        ".three": [
            mm(still["keel_z_m"]),
            f"{still['pitch_deg']:.1f}°",
            mm(still["min_wall_clearance_m"]),
            f"{abs(still['roll_deg']):.1f}°",
            f"All {fluid} particles",
            f"{100 * borne:.0f}% of the buoy",
        ],
    }


NEW_TO_03 = ("celadon", "shard", "bowl", "voronoi", "ceramic", "89/89")
NEW_TO_04 = ("scarab", "beetle", "chitin", "tripod", "16,632", "70/70")
NEW_TO_05 = ("flume", "buoy", "sluice", "bore wave", "wcsph", "akinci", "mercury", "2,304", "67/67")
VOTIVE = Study(
    id="votive_dew",
    number="01",
    title="Votive Dew",
    folder="",
    shots="",
    passes=("votive_scene.mp4", "votive_materials.mp4", "votive_film.mp4"),
    edit_clips=(
        "edit_02_sunset_amber.mp4",
        "edit_03_rainstorm.mp4",
        "edit_04_morning_frost.mp4",
        "edit_05_mechanical_brass.mp4",
    ),
    still=38,
    pins={38: "Capillary Neck Pinch-Off", 44: "Snap-Back Recoil & Satellites", 54: "Snap-Back Recoil & Satellites"},
    clock=lambda frame: f"{frame / 0.3:.1f} / 240.0 ms physical",
    camera="side90",
    excerpts=VOTIVE_EXCERPTS,
    trace=votive_trace,
    claims=votive_claims,
    foreign=("scarf", "horn", "cloth", "silk", "yarn", "56/56", "capstan", "provenance", *NEW_TO_03, *NEW_TO_04, *NEW_TO_05, "bvh"),
    counted=False,
)
SCARF = Study(
    id="provenance_scarf",
    number="02",
    title="Provenance Scarf",
    folder="provenance/",
    shots="prov_",
    passes=("provenance_scene.mp4", "provenance_materials.mp4", "provenance_film.mp4"),
    edit_clips=(
        "edit_02_indigo_monsoon.mp4",
        "edit_03_saffron_sandstorm.mp4",
        "edit_04_rime_blizzard.mp4",
        "edit_05_gilded_chainmail.mp4",
    ),
    still=48,
    pins={12: "Airborne Approach", 26: "Horn Catch & Capstan Lock", 48: "Unpinned Capstan Billow"},
    clock=lambda frame: "1.0× real-time",
    camera="top_iso",
    excerpts=SCARF_EXCERPTS,
    trace=scarf_trace,
    claims=scarf_claims,
    foreign=(
        *("leaf", "dew", "droplet", "neck", "71/71", "satellite", "votive", "macro", "millisecond", "ms physical"),
        *NEW_TO_03,
        *NEW_TO_04,
        *NEW_TO_05,
        "bvh",
    ),
)
CELADON = Study(
    id="celadon_shatter",
    number="03",
    title="Celadon Shatter",
    folder="celadon/",
    shots="celadon_",
    passes=("celadon_scene.mp4", "celadon_materials.mp4", "celadon_film.mp4"),
    edit_clips=(
        "edit_02_bohemian_crystal.mp4",
        "edit_03_kintsugi_ember.mp4",
        "edit_04_glacial_ice.mp4",
        "edit_05_cathedral_glass.mp4",
    ),
    still=24,
    pins={17: "Stress-Wave Fracture", 24: "42-Shard Debris Scatter", 56: "Slate Bounce & Settle"},
    clock=lambda frame: f"{frame / 0.12:.1f} / 600.0 ms physical",
    camera="slab_ortho",
    excerpts=CELADON_EXCERPTS,
    trace=celadon_trace,
    claims=celadon_claims,
    foreign=(
        *("leaf", "dew", "droplet", "neck", "71/71", "satellite", "votive", "macro"),
        *("scarf", "horn", "cloth", "silk", "yarn", "56/56", "capstan", "provenance"),
        *NEW_TO_04,
        *NEW_TO_05,
        "bvh",
    ),
    presets=(0,),
)
SCARAB = Study(
    id="brass_scarab",
    number="04",
    title="Brass Scarab",
    folder="scarab/",
    shots="scarab_",
    passes=("scarab_scene.mp4", "scarab_materials.mp4", "scarab_film.mp4"),
    edit_clips=(
        "edit_02_watchmaker_brass.mp4",
        "edit_03_obsidian_lacquer.mp4",
        "edit_04_morning_rime.mp4",
        "edit_05_porcelain_kintsugi.mp4",
    ),
    still=36,
    pins={12: "Lower Stride", 36: "Step Ascent", 64: "Upper Stride"},
    clock=lambda frame: "1.0× real-time",
    camera="side90_gait",
    excerpts=SCARAB_EXCERPTS,
    trace=scarab_trace,
    claims=scarab_claims,
    foreign=(  # but not "horn", because this one has a horn of its own
        *("leaf", "dew", "droplet", "neck", "71/71", "satellite", "votive", "macro", "millisecond", "ms physical"),
        *("scarf", "cloth", "silk", "yarn", "56/56", "capstan", "provenance"),
        *NEW_TO_03,
        *NEW_TO_05,
    ),
    presets=(0,),
    film_code="camera/rig.py",
    offline=(1, 3),
)
FLUME = Study(
    id="flume_buoy",
    number="05",
    title="Flume Buoy",
    folder="flume/",
    shots="flume_",
    passes=("flume_scene.mp4", "flume_materials.mp4", "flume_film.mp4"),
    edit_clips=(
        "edit_02_amber_botanical.mp4",
        "edit_03_liquid_mercury.mp4",
        "edit_04_bioluminescent_surge.mp4",
        "edit_05_glacial_melt.mp4",
    ),
    still=34,
    pins={16: "Bore Surge", 34: "Impact & Heave", 56: "Reflection & Righting"},
    clock=lambda frame: f"{frame / 0.24:.1f} / 300.0 ms physical",
    camera="side90_flume",
    excerpts=FLUME_EXCERPTS,
    trace=flume_trace,
    claims=flume_claims,
    foreign=(
        *("leaf", "dew", "droplet", "neck", "71/71", "satellite", "votive", "macro"),
        *("scarf", "horn", "cloth", "silk", "yarn", "56/56", "capstan", "provenance"),
        *NEW_TO_03,
        *NEW_TO_04,
    ),
    presets=(0,),
    offline=(2, 4),
)
STUDIES = {study.id: study for study in (VOTIVE, SCARF, CELADON, SCARAB, FLUME)}
OTHERS = (SCARF, CELADON, SCARAB, FLUME)  # all but the one a clean address opens
SHEETS = ("heldout_sheet.png", "ratchet_before_after.png", "physics_diagnostics.png")
MEDIA = [s.folder + name for s in STUDIES.values() for name in (*s.passes, *s.edit_clips, *SHEETS)]


def owner(name):
    """The study a file inside showcase/media/ belongs to. Study 01 has no folder of its own."""
    return next((s for s in STUDIES.values() if s.folder and name.startswith(s.folder)), VOTIVE)


def shown_value(value):
    """One cell of the certificate table. Studies 03 to 05 also certify the order of their phases."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):  # the SHA-256 of Study 05's particle archive
        return f"{value[:12]}…"
    return f"{len(value)} in order" if isinstance(value, list) else f"{value:.4g}"


# One role by name, several in a loop, or every pane of a tank at once.
PAINT = re.compile(
    r'ctx\.paint(?:\(\s*"(\w+)"|_(vessel)\()|for role in \(([^)]*)\):\s+ctx\.paint\(role\b|shaders\.(tank_glass)\('
)


def painted_roles(source):
    """Every material role an edit repaints, in the order it does so."""
    roles = []
    for one, vessel, several, panes in PAINT.findall(source):
        roles += re.findall(r"\w+", several) or [one or vessel or panes]
    return [role for role in dict.fromkeys(roles) if role != "weather"]


def study_data(study):
    trace = json.loads((study.world / "physics" / "physics_trace.json").read_text())
    manifest = json.loads((study.world / "world.json").read_text())
    phases, gauges = study.trace(study.world, trace["frames"], study.cert)
    edits = []
    for edit in manifest["edits"]:
        source = (ROOT / edit["source"]).read_text()
        # Studies 04 and 05 call their sun the key. An indoor edit may have neither, and its strongest lamp is
        # the rim strip. An edit that keeps the color of the base sun leaves it to the default in the rig.
        rig = (study.world / "lighting" / "rig.py").read_text()
        lamps = (
            re.search(rf"\b{lamp}_color(?:: tuple = |=)(\([^)]*\))", text)
            for text in (source, rig)
            for lamp in ("sun", "key", "rim")
        )
        sun = next(filter(None, lamps))
        edits.append(
            {
                "id": edit["id"],
                "label": edit["label"],
                "prompt": edit["prompt"],
                "path": edit["source"],
                "apply": edit["featured_lines"],
                "code": source.rstrip("\n"),
                "paints": painted_roles(source),
                "sun": _srgb(ast.literal_eval(sun[1])),
            }
        )
    return {
        "phases": phases,
        "trace": gauges,
        "files": {path: excerpts(study.world, path, wanted) for path, wanted in study.excerpts.items()},
        "edits": edits,
        "checks": [
            [name.replace("_", " "), shown_value(c["value"]), c.get("comparison") or c["op"], shown_value(c["threshold"])]
            for name, c in study.cert["checks"].items()
        ],
    }


@cache
def page_data():
    """Everything index.html quotes from the repository, per study."""
    return {study.id: study_data(study) for study in STUDIES.values()}


def sync(page):
    # `<` would let a string in the source close the script element early.
    data = json.dumps(page_data(), ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = page.read_text()
    page.write_text(BLOCK.sub(lambda m: m[1] + data + m[3], html, count=1))
    print(f"Synced {page.relative_to(ROOT)} ({len(data) / 1024:.0f} KB of source and trace)")


class RangeHandler(SimpleHTTPRequestHandler):
    """Static files with byte ranges, as GitHub Pages serves them."""

    def log_message(self, *_):
        pass

    def do_GET(self):
        wanted = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        path = Path(self.translate_path(self.path))
        if not wanted or not path.is_file():
            return super().do_GET()
        body = path.read_bytes()
        start, end = int(wanted[1]), min(int(wanted[2] or len(body) - 1), len(body) - 1)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self.wfile.write(body[start : end + 1])

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):  # Chrome drops ranges it no longer needs
            self.close_connection = True


class Server(ThreadingHTTPServer):
    request_queue_size = 128  # three browsers overflow the default backlog of five


class Report:
    def __init__(self, part):
        self.part, self.failed, self.lines = part, [], []

    def check(self, name, ok, detail=""):
        if not ok:
            self.failed.append(f"{self.part}: {name}")
        self.lines.append(f"{'pass' if ok else 'FAIL'}  {self.part:11} {name}{f'  [{detail}]' if detail != '' else ''}")


def finished(path):
    """Whether a render is complete. The batch may be writing it right now."""
    if not path.is_file():
        return False
    data = path.read_bytes()
    if path.suffix == ".png":
        return data.endswith(b"IEND\xaeB`\x82")
    at, boxes = 0, set()
    while at + 8 <= len(data):
        size = int.from_bytes(data[at : at + 4])
        boxes.add(data[at + 4 : at + 8])
        if size < 8:
            return False
        at += size
    return at == len(data) and {b"ftyp", b"moov", b"mdat"} <= boxes


def watch(page, base, pending):
    """Collect console errors, exceptions and any request that leaves the site."""
    problems, outside = [], []
    waiting = tuple(f"/media/{name}" for name in pending)

    def console(message):
        url = (message.location or {}).get("url", "")
        if message.type == "error" and not url.endswith(waiting):
            problems.append(f"{message.text} {url}")

    page.on("console", console)
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("request", lambda r: r.url.startswith((base, "data:", "blob:")) or outside.append(r.url))
    if waiting:  # a render that lands halfway through must not change what this run expects
        page.route(lambda url: url.endswith(waiting), lambda route: route.fulfill(status=404))
    return problems, outside


def scope(study):
    return f'[data-for="{study.id}"]'


def scroll_through(page):
    """Bring every lazy image near the viewport once."""
    height = page.evaluate("document.documentElement.scrollHeight")
    for y in range(0, height, 500):
        page.evaluate("y => scrollTo({ top: y, behavior: 'instant' })", y)
        page.wait_for_timeout(40)
    page.wait_for_load_state("networkidle")


def overflow(page):
    return page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")


def scroll_to(page, selector):
    page.evaluate(
        """s => {
            const node = [...document.querySelectorAll(s)].find(n => n.checkVisibility());
            const bar = document.querySelector('.bar').offsetHeight + 14;
            scrollTo({ top: node.getBoundingClientRect().top + scrollY - bar, behavior: 'instant' });
        }""",
        selector,
    )


def shoot(page, study, name, selector=None):
    if selector:
        scroll_to(page, selector)
        page.wait_for_timeout(700)
    page.screenshot(path=str(SHOTS / f"{study.shots}{name}.png"))


def rendered_code(page, selector):
    """[[line number, text], ...] exactly as a visitor sees it."""
    return page.eval_on_selector_all(
        f"{selector} .row", "rows => rows.map(r => [+r.dataset.n, r.textContent.replace(/\\n$/, '')])"
    )


def matches_source(rows, path):
    lines = path.read_text().splitlines()
    return bool(rows) and all(lines[number - 1] == text for number, text in rows)


def number_in(text):
    return float(re.search(r"[+−]?[\d.]+", text)[0].replace("−", "-"))


# Everything a visitor can read or hear, except quoted code and the links between studies.
VISIBLE_TEXT = """() => {
    const skip = '.studies, .onward, .listing, .index, .files, script, style';
    const said = [document.title];
    for (const node of document.querySelectorAll('body *')) {
        if (node.closest(skip) || !node.checkVisibility()) continue;
        for (const child of node.childNodes) if (child.nodeType === 3 && child.data.trim()) said.push(child.data.trim());
        for (const name of ['alt', 'aria-label', 'aria-valuetext', 'title', 'src', 'data-src']) {
            if (node.getAttribute(name)) said.push(node.getAttribute(name));
        }
    }
    return said;
}"""


def check_no_leftovers(page, report, study):
    said = page.evaluate(VISIBLE_TEXT)
    found = [text for text in said if any(word in text.lower() for word in study.foreign)]
    report.check(f"nothing from another study shows in {study.title}", len(said) > 100 and not found, found[:3] or f"{len(said)} strings")
    media = [text for text in said if text.startswith("media/")]
    ours = all(owner(text.removeprefix("media/")) is study for text in media)
    report.check(f"every picture and clip belongs to {study.title}", bool(media) and ours, f"{len(media)} files")


def check_stage(page, report, study, have):
    deck, source = f"{scope(study)} .stage-deck", f"{scope(study)} .source"
    state = lambda key: page.get_attribute(deck, f"data-{key}")
    tabs = {"scene": "physics/solver.py", "materials": "materials/shaders.py", "film": study.film_code}
    data, clips = page_data()[study.id], study.clips
    page.locator(deck).scroll_into_view_if_needed()

    for frame, phase in study.pins.items():
        page.click(f"{deck} [data-jump='{frame}']")
        shown = (state("frame"), page.inner_text(f"{deck} [data-out=phase]"), page.inner_text(f"{deck} [data-out=time]"))
        report.check(f"pin jumps to frame {frame}", shown == (str(frame), phase, f"{frame / 24:.2f}"), shown)
        lit = page.locator(f"{source} .index button.live").count()
        report.check(f"code lights up at frame {frame}", lit > 0, f"{lit} functions")
        for key, values in data["trace"].items():
            text = page.inner_text(f"{deck} [data-out={key}]")
            ok = text == "Released" if key == "neck" and not values[frame] else number_in(text) == values[frame]
            if not ok:
                report.check(f"{key} gauge matches the trace at frame {frame}", False, text)
    clock = page.inner_text(f"{deck} .clock")
    wanted = study.clock(frame)
    report.check("clock states the study's own time scale", wanted in clock, wanted)
    lights = {}
    for phase, start in enumerate(data["phases"]):
        page.fill(f"{deck} input[type=range]", str(start))
        lights[phase] = tuple(page.eval_on_selector_all(f"{source} .row.live", "rows => rows.map(r => r.dataset.n)"))
    report.check("lit lines change with every phase", len(set(lights.values())) == len(lights), [len(x) for x in lights.values()])

    last = max(study.pins)
    page.click(f"{deck} [data-jump='{last}']")
    time_of = f"document.querySelector('{deck} .layer.on video').currentTime"
    for name in ("materials", "film", "scene"):
        page.click(f"{deck} [data-show='{name}']")
        page.wait_for_selector(f"{deck} .layer.on[data-clip='{name}']")
        page.wait_for_timeout(200)
        ok = state("active") == name and page.get_attribute(source, "data-file") == tabs[name]
        pressed = page.eval_on_selector_all(f"{deck} [data-show][aria-pressed=true]", "b => b.map(x => x.dataset.show)")
        report.check(f"{name} pass shows with {tabs[name]}", ok and pressed == [name] and state("frame") == str(last))
        if clips[name] in have:
            at = page.evaluate(time_of)
            report.check(f"{name} video holds the timestamp", abs(at - (last + 0.5) / 24) < 0.002, f"{at:.4f} s")
            report.check(f"{name} stays paused", state("playing") == "false" and state("source") == "video")

    page.click(f"{deck} .play")
    page.wait_for_timeout(250)
    before = page.evaluate(f"({{ t: {time_of}, now: performance.now() }})")
    page.click(f"{deck} [data-show='film']")
    page.wait_for_selector(f"{deck} .layer.on[data-clip='film']")
    page.wait_for_timeout(250)
    report.check("switching mid-play keeps playing", state("playing") == "true" and state("active") == "film")
    if clips["film"] in have and clips["scene"] in have:
        after = page.evaluate(f"({{ t: {time_of}, now: performance.now(), paused: document.querySelector('{deck} .layer.on video').paused }})")
        lag = (after["now"] - before["now"]) / 1000 - (after["t"] - before["t"]) % 3
        report.check("switch costs under 0.25 s of film", -0.05 < lag < 0.25 and not after["paused"], f"{1000 * lag:.0f} ms")
    page.click(f"{deck} .play")
    report.check("pause button stops playback", state("playing") == "false")

    page.fill(f"{deck} input[type=range]", "71")
    report.check("scrubber reaches the last frame", state("frame") == "71" and page.inner_text(f"{deck} [data-out=time]") == "2.96")

    for path in study.excerpts:
        page.click(f"{source} .files [data-file='{path}']")
        rows = rendered_code(page, source)
        shown = page.inner_text(f"{source} .path") == f"worlds/{study.id}/{path}"
        report.check(f"{path} matches the repository", shown and matches_source(rows, study.world / path), f"{len(rows)} lines")


def check_wipe(page, report, study):
    deck = f"{scope(study)} .stage-deck"
    wipe, grip = f"{deck} .wipe", f"{deck} .grip"
    now = lambda: page.get_attribute(grip, "aria-valuenow")
    page.click(f"{deck} .compare")
    page.wait_for_selector(f"{wipe}:visible")
    page.wait_for_timeout(400)
    loaded = page.eval_on_selector_all(
        f"{wipe} img", "(all, end) => all.every(i => i.naturalWidth === 1280 && i.src.endsWith(end))", f"_{study.still}.png"
    )
    held = page.get_attribute(deck, "data-frame") == str(study.still)
    report.check(f"wipe opens on the frame {study.still} stills", loaded and held)
    start = float(now()) / 100
    box = page.locator(wipe).bounding_box()
    y = box["y"] + box["height"] / 2
    page.mouse.move(box["x"] + box["width"] * 0.6, y)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.2, y, steps=6)
    page.mouse.up()
    clip = page.evaluate(f"getComputedStyle(document.querySelector('{wipe} .over')).clipPath")
    report.check("wipe follows a drag", now() == "20" and "80%" in clip.replace("79.9", "80"), clip)
    page.keyboard.press("ArrowRight")
    report.check("wipe follows the arrow keys", now() == "22")
    page.keyboard.press("End")
    report.check("wipe reaches full wireframe", now() == "100")
    report.check("no pass looks selected during a wipe", page.locator(f"{deck} .seg [aria-pressed=true]").count() == 0)
    page.mouse.click(box["x"] + box["width"] * start, y)
    shoot(page, study, "desktop_wipe", deck)
    seen = page.evaluate(WHOLE_MEDIA, wipe)
    report.check("wipe shows both stills whole and undistorted", not seen["wrong"] and seen["img"] == 2, seen["wrong"][:4] or "")
    page.click(f"{deck} [data-show='scene']")
    report.check("choosing a pass closes the wipe", page.locator(f"{wipe}:visible").count() == 0)


def check_edits(page, report, study, have):
    deck, note, seen = f"{scope(study)} .edit-deck", f"{scope(study)} .note", set()
    page.locator(f"{deck} .screen").scroll_into_view_if_needed()
    page.fill(f"{deck} input[type=range]", str(study.still))
    for edit in page_data()[study.id]["edits"]:
        page.click(f"{deck} [data-show='{edit['id']}']")
        page.wait_for_selector(f"{deck} .layer.on[data-clip='{edit['id']}']")
        page.wait_for_timeout(200)
        prompt = page.inner_text(f"{note} [data-note=prompt]").strip("“”")
        rows, path = rendered_code(page, note), ROOT / edit["path"]
        seen.add(prompt)
        report.check(f"{edit['id']} shows its own direction", prompt == edit["prompt"])
        in_range = [rows[0][0], rows[-1][0]] == edit["apply"]
        report.check(f"{edit['id']} shows its own apply()", in_range and matches_source(rows, path), edit["apply"])
        source, frame = (page.get_attribute(deck, f"data-{key}") for key in ("source", "frame"))
        clip = "video" if study.clips[edit["id"]] in have else "still"
        report.check(f"{edit['id']} holds frame {study.still}", frame == str(study.still) and source == clip, source)
        painted = page.inner_text(f"{note} [data-note=paints]")
        report.check(f"{edit['id']} names everything it repaints", "undefined" not in painted, painted)
        if study.counted:
            # Counts are typed into the page. A total may be spread over the rime sites, or be
            # the default of a helper that the edit calls from its kit.
            code, kit = path.read_text(), path.with_name("kit.py")
            for helper in re.findall(r"\bkit\.(\w+)\(", code) if kit.is_file() else ():
                code += re.search(rf"def {helper}\([^)]*", kit.read_text())[0]
            known = {int(n) for n in re.findall(r"\b\d+\b", code)}
            known.add(sum(map(int, re.findall(r'"\w+": \((\d+),', code))))
            adds = page.inner_text(f"{note} [data-note=adds]")
            counts = [int(n.replace(",", "")) for n in re.findall(r"\b\d[\d,]*\d\b", adds)]
            report.check(f"{edit['id']} ledger matches its code", set(counts) <= known, adds)
    report.check("five distinct directions", len(seen) == 5)
    page.click(f"{note} .whole")
    rows = rendered_code(page, note)
    report.check("whole file expands", matches_source(rows, path) and rows[0][0] == 1, f"{len(rows)} lines")
    page.click(f"{note} .whole")


# Every picture and clip on show must be whole and in proportion. A box can have the right shape
# and still lose its edges to a parent, a transform or a mask, so those are looked at too.
WHOLE_MEDIA = """within => {
    const wrong = [], seen = { img: 0, video: 0 };
    for (const node of document.querySelectorAll(`${within} img, ${within} video`)) {
        const kind = node.localName, box = node.getBoundingClientRect();
        const wide = kind === 'img' ? node.naturalWidth : node.videoWidth, high = kind === 'img' ? node.naturalHeight : node.videoHeight;
        const name = (node.currentSrc || node.src).split('/').pop();
        if (!node.checkVisibility() || !box.width) continue;
        const style = getComputedStyle(node), say = text => wrong.push(`${name}: ${text}`);
        if (style.objectFit === 'cover' || style.objectFit === 'none') say(`object-fit ${style.objectFit}`);
        if (!wide) continue;  // nothing loaded to measure
        seen[kind]++;
        const off = box.width / box.height / (wide / high) - 1;
        if (Math.abs(off) > .015) say(`${(100 * off).toFixed(1)}% off its own shape`);
        if (box.left < -1 || box.right > innerWidth + 1) say('runs off the side of the page');
        for (let at = node; at !== document.body; at = at.parentElement) {
            const look = getComputedStyle(at), edge = at.getBoundingClientRect();
            const wipe = at === node && at.matches('.wipe .over');  // the curtain is meant to cut
            if (look.transform !== 'none' || look.maskImage !== 'none' || (look.clipPath !== 'none' && !wipe)) say(`moved or masked by <${at.localName} class="${at.className}">`);
            const over = Math.max(edge.left - box.left, box.right - edge.right, edge.top - box.top, box.bottom - edge.bottom);
            if (at !== node && look.overflow !== 'visible' && over > 1) say(`loses ${over.toFixed(0)} px to ${at.className || at.localName}`);
        }
    }
    return { wrong: [...new Set(wrong)], ...seen };
}"""


def check_whole(page, report, study, view, have):
    """No crop, no stretch, for everything this study shows at this size. Scroll through first."""
    size = "{width} x {height}".format(**page.viewport_size)
    clips = sum(clip in have for clip in study.clips.values()) + 2 * (study.clips["film"] in have)  # and twice in the hero
    ready = "([s, n]) => [...document.querySelectorAll(s + ' video')].filter(v => v.videoWidth).length >= n"
    arrived = becomes_true(page, ready, [scope(study), clips])
    found = page.evaluate(WHOLE_MEDIA, "body")
    counted = f"{found['img']} images, {found['video']} clips"
    whole = not found["wrong"] and arrived and found["img"] > 12 and found["video"] >= clips
    report.check(f"{view} is whole and undistorted at {size}", whole, found["wrong"][:4] or counted)


def check_hero_clear(page, report, study):
    """The words and the pause button sit beside the hero film, never on it."""
    touching = page.evaluate(
        """scope => {
            const film = document.querySelector(scope + '.hero-film').getBoundingClientRect();
            const near = [...document.querySelectorAll('.hero-copy h1, .hero-copy p, .hero-pause, .facts, .bar')].filter(n => n.checkVisibility());
            return near.filter(n => { const b = n.getBoundingClientRect(); return b.top < film.bottom - 1 && b.bottom > film.top + 1 && b.left < film.right && b.right > film.left; }).map(n => n.className || n.localName);
        }""",
        scope(study),
    )
    report.check("nothing covers the hero film", not touching, touching or "{width} x {height}".format(**page.viewport_size))


def turned(points, quaternion):
    """Points rotated by a unit quaternion, scalar part first."""
    w, axis = quaternion[0], np.asarray(quaternion[1:])
    once = np.cross(axis, points)
    return points + 2 * w * once + 2 * np.cross(axis, once)


@contextmanager
def worlds_importable():
    """Import from worlds/ and leave no bytecode behind in it."""
    kept, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    sys.path.insert(0, str(ROOT))
    try:
        yield
    finally:
        sys.path.remove(str(ROOT))
        sys.dont_write_bytecode = kept


def check_celadon_camera(report):
    """Study 03's hero camera, held to the certified trace. The sphere only ever rolls forward, so it
    must never slip back on screen, and the frame must hold it and all 42 shards from start to end."""
    with worlds_importable():
        from worlds.celadon_shatter.camera.rig import project
        from worlds.celadon_shatter.physics import SCENE_SCALE, build_bowl_shards_si
    trace = json.loads((CELADON.world / "physics" / "physics_trace.json").read_text())
    shards, frames = build_bowl_shards_si().shards, trace["frames"]
    up = 1 - (2 * np.arange(400) + 1) / 400  # a spiral of points over the unit sphere
    around, out = np.arange(400) * np.pi * (3 - 5**0.5), np.sqrt(1 - up**2)
    ball = trace["params"]["sphere_radius_m"] * np.column_stack((out * np.cos(around), out * np.sin(around), up))
    across, corners = [], []
    for f in frames:
        centre = np.array(f["sphere"]["pos_m"])
        bodies = [turned(s.vertices - s.com, at["quat_wxyz"]) + at["pos_m"] for s, at in zip(shards, f["shards"], strict=True)]
        across.append(project("hero", f["frame"], [centre * SCENE_SCALE])[0, 0])
        seen = project("hero", f["frame"], np.vstack((ball + centre, *bodies)) * SCENE_SCALE)
        corners.append((*seen.min(0), *seen.max(0)))
    steps, corners = np.diff(across), np.array(corners)
    slowest = f"{across[0]:.3f} to {across[-1]:.3f}, smallest step {steps.min():+.5f} at frame {steps.argmin()}"
    report.check("Study 03 sphere never drifts back on screen", len(steps) == 71 and steps.min() >= -1e-6, slowest)
    low, high = corners[:, :2].min(0), corners[:, 2:].max(0)
    inside = len(shards) == 42 and low.min() >= 0.03 and high.max() <= 0.97
    held = f"across {low[0]:.3f} to {high[0]:.3f}, up {low[1]:.3f} to {high[1]:.3f}"
    report.check("Study 03 sphere and 42 shards stay in frame", inside, held)


def check_scarab_camera(report):
    """Study 04's hero camera, held to the certified trace. The beetle never walks backward, so its body
    must gain on the frame at every step, even at rest. The frame must hold every vertex of all 21 parts."""
    with worlds_importable():
        from worlds.brass_scarab.camera.rig import project
        from worlds.brass_scarab.physics import SCENE_SCALE, build_scarab_rig_si

    frames = json.loads((SCARAB.world / "physics" / "physics_trace.json").read_text())["frames"]
    parts, across, corners = build_scarab_rig_si(), [], []
    for f in frames:
        poses = f["links"] + f["antennae"]
        across.append(project("hero", f["frame"], [np.array(poses[0]["pos_m"]) * SCENE_SCALE])[0, 0])
        posed = [turned(part.vertices, at["quat_wxyz"]) + at["pos_m"] for part, at in zip(parts, poses, strict=True)]
        seen = project("hero", f["frame"], np.vstack(posed) * SCENE_SCALE)
        corners.append((*seen.min(0), *seen.max(0)))
    steps, corners = np.diff(across), np.array(corners)
    ends = (f"{across[0]:.3f}", f"{across[-1]:.3f}")
    forward = len(steps) == 71 and steps.min() > 0.001 and ends == ("0.329", "0.672")
    path = f"{ends[0]} to {ends[1]}, {(steps < 0).sum()} reversals, smallest step {steps.min():+.5f} at frame {steps.argmin()}"
    report.check("Study 04 body never drifts back on screen", forward, path)
    low, high = corners[:, :2].min(0), corners[:, 2:].max(0)
    held = f"across {low[0]:.3f} to {high[0]:.3f}, up {low[1]:.3f} to {high[1]:.3f}"
    report.check("Study 04 all 21 beetle parts stay in frame", len(parts) == 21 and low.min() >= 0.03 and high.max() <= 0.97, held)


def check_flume_camera(report):
    """Study 05's hero camera, held to the certified trace. The front of the bore only ever runs forward, so it
    must gain on the frame at every step. The buoy may only slip back where the solver itself carries it back.
    The frame must hold the whole envelope of the buoy, lantern included, from start to end."""
    with worlds_importable():
        from worlds.flume_buoy.camera.rig import STILL_POOL, project
        from worlds.flume_buoy.physics.solver import ASPECT, HULL, LAMP, SCENE_SCALE

    frames = json.loads((FLUME.world / "physics" / "physics_trace.json").read_text())["frames"]
    around = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    shell = np.vstack(
        [
            np.column_stack((wide * r * np.cos(around), r * np.sin(around), np.full(48, z)))
            for profile, wide in ((HULL, ASPECT), (LAMP, 1.0))
            for z, r in profile
        ]
    )
    front, buoy, corners = [], [], []
    for f in frames:
        at = lambda points: project("hero", f["frame"], np.atleast_2d(points) * SCENE_SCALE)
        front.append(at((f["x_front_m"], 0.0, STILL_POOL))[0, 0])
        buoy.append(at(f["pos_m"])[0, 0])
        seen = at(turned(shell, f["quat_wxyz"]) + f["pos_m"])
        corners.append((*seen.min(0), *seen.max(0)))
    steps, slips = np.diff(front), np.flatnonzero(np.diff(buoy) < 0)
    path = f"{front[0]:.3f} to {front[-1]:.3f}, smallest step {steps.min():+.5f} at frame {steps.argmin()}"
    report.check("Study 05 bore never drifts back on screen", len(steps) == 71 and steps.min() > 0, path)
    carried = np.diff([f["pos_m"][0] for f in frames]) < 0
    path = f"{buoy[0]:.3f} to {max(buoy):.3f}, slips back only with the returning wave, frames {spans(slips.tolist())}"
    report.check("Study 05 buoy drifts back only when the water takes it", carried[slips].all() and slips.min() > 53, path)
    corners = np.array(corners)
    low, high = corners[:, :2].min(0), corners[:, 2:].max(0)
    held = f"across {low[0]:.3f} to {high[0]:.3f}, up {low[1]:.3f} to {high[1]:.3f}"
    report.check("Study 05 whole buoy stays in frame", low.min() >= 0.03 and high.max() <= 0.97, held)


def check_lightbox(page, report, study, pending):
    opened, wrong = 0, []
    buttons = page.locator(f"{scope(study)} .zoom")
    for button in buttons.all():
        name = button.locator("img").get_attribute("src").removeprefix("media/")
        if name in pending:
            continue
        button.click()
        page.wait_for_function(
            "name => { const i = document.querySelector('#lightbox img'); return i.naturalWidth > 0 && i.src.endsWith(name); }", arg=name
        )
        opened += page.locator("#lightbox[open]").count()
        wrong += page.evaluate(WHOLE_MEDIA, "#lightbox")["wrong"]
        page.keyboard.press("Escape") if opened % 2 else page.click("#lightbox [data-close]")
        if page.locator("#lightbox[open]").count():
            report.check(f"lightbox closes on {name}", False)
            return
    waiting = sum(name.endswith(".png") and owner(name) is study for name in pending)
    report.check("lightbox opens and closes on every graphic", opened == buttons.count() - waiting, f"{opened} graphics")
    report.check("lightbox shows every graphic whole and undistorted", not wrong, wrong[:4] or f"{opened} graphics")


def claims(study):
    """The four headline cards, and every other number typed into the page's prose."""
    checks = study.cert["checks"]
    tally = f"{sum(c['passed'] for c in checks.values())}/{len(checks)}"
    cards, prose = study.claims(study, lambda name: checks[name]["value"], study.cert["summary"])
    return tally, [tally, *cards], prose


def check_headlines(page, report, study):
    """The large numbers are typed into the page, so hold them to the certificate."""
    tally, cards, prose = claims(study)
    shown = page.eval_on_selector_all(f"{scope(study)} .proof dd", "all => all.map(d => d.textContent)")
    report.check("certificate cards match physics_cert.json", shown == cards, shown)
    report.check("badge matches physics_cert.json", page.inner_text(".badge b:visible") == f"{tally} Physics Verified")
    for selector, wanted in prose.items():
        text = page.locator(f"{scope(study)} {selector}, {scope(study)}{selector}").first.text_content().replace("\xa0", " ")
        absent = [w for w in wanted if w not in text]
        report.check(f"{selector} numbers match the solver", not absent, absent or wanted)
    count = tally.split("/")[1]
    section = page.inner_text(f"#physics {scope(study)} .checks summary") + page.inner_text(f"#how {scope(study)} .console")
    report.check("check count is right in the table and the console", section.count(f"{count} ") == 2)
    listed = page.eval_on_selector_all(f"{scope(study)} .checks tbody tr", "all => all.length")
    report.check("certificate table lists every check", listed == int(count), listed)


def check_commands(page, report, study):
    form = f"{scope(study)} .builder"
    edit = page_data()[study.id]["edits"][3]["id"]
    for name, value in (("edit", edit), ("stage", "materials"), ("camera", study.camera), ("frames", "0-71")):
        page.select_option(f"{form} [name={name}]", value)
    text = page.inner_text(f"{scope(study)} .render")
    wanted = (f"--python worlds/{study.id}/build_world.py", f"--edit {edit}", "--stage materials", f"--camera {study.camera}", "--frames 0-71")
    runner = (study.world / "build_world.py").read_text()
    flags = {f for f in re.findall(r"--[a-z-]+", text) if f not in ("--background", "--factory-startup", "--python")}
    known = all(f'"{flag}"' in runner for flag in flags)
    report.check("command builder writes real flags", all(w in text for w in wanted) and known, " ".join(sorted(flags)))
    report.check("full clip adds an encode step", page.is_visible(f"{scope(study)} .encode"))
    offered = {name: page.eval_on_selector_all(f"{form} [name={name}] option", "all => all.map(o => o.value)") for name in ("edit", "camera", "frames")}
    manifest = json.loads((study.world / "world.json").read_text())
    real = offered["edit"] == [e["id"] for e in manifest["edits"]] and offered["camera"] == [c["id"] for c in manifest["cameras"]]
    report.check("every edit and camera on offer exists", real, offered["camera"])
    frames = [*map(str, (*study.presets, *study.pins)), "0-71"]
    report.check("frame presets match the pins", offered["frames"] == frames, offered["frames"])
    verify = page.inner_text(f"{scope(study)} .verify")
    ok = verify == f"python3 worlds/{study.id}/physics/verify_physics.py" and (ROOT / verify.split()[1]).is_file()
    report.check("verify command points at a real script", ok, verify)


def check_layout(page, report, study):
    """Bugs that load without an error and only show in a picture."""
    boxes = page.evaluate(
        """scope => {
            const at = s => document.querySelector(scope + s).getBoundingClientRect();
            return { thumb: at(' .rail img').width / at(' .rail img').height,
                     code: at(' .source').height, player: at(' .stage-deck').height };
        }""",
        scope(study),
    )
    report.check("thumbnails are 16:9, like the films", 1.74 < boxes["thumb"] < 1.82, f"{boxes['thumb']:.3f}:1")
    tops = page.eval_on_selector_all(f"{scope(study)} .rail img", "all => all.map(i => Math.round(i.getBoundingClientRect().top))")
    report.check("thumbnails share one line", len(tops) == 5 and len(set(tops)) == 1)
    if page.viewport_size["width"] > 960:
        report.check("code panel is as tall as the player", abs(boxes["code"] - boxes["player"]) < 2, f"{boxes['code']:.0f} px")


def becomes_true(page, script, arg=None):
    """Give a loaded machine up to eight seconds, and return as soon as it is ready."""
    from playwright.sync_api import TimeoutError

    try:
        page.wait_for_function(script, arg=arg, timeout=8000)
    except TimeoutError:
        return False
    return True


def hero_plays(page, study):
    playing = "scope => [...document.querySelectorAll(scope + '.hero-film video')].some(v => !v.paused && v.currentTime > 0)"
    return becomes_true(page, playing, scope(study))


def clip_rests_at(page, deck, frame):
    """The clip on show has loaded and sits in the middle of this frame."""
    resting = """([deck, t]) => {
        const root = document.querySelector(deck), video = root.querySelector('.layer.on video');
        return root.dataset.source === 'video' && !video.seeking && Math.abs(video.currentTime - t) < .002;
    }"""
    return becomes_true(page, resting, [deck, (frame + 0.5) / 24])


def address(study):
    return "showcase/index.html" + ("" if study is VOTIVE else f"?study={study.id}")


# Each part gets its own browser, so several can run at once.
def part_overview(study, open_page, report, have, pending):
    page = open_page("" if study is VOTIVE else f"#study={study.id}")
    page.wait_for_url("**/showcase/index.html*")
    page.wait_for_load_state("load")
    current = page.get_attribute(".studies a[aria-current]", "data-open")
    report.check("root address opens this study", current == study.id, page.url.split("/", 3)[3])
    page.wait_for_timeout(1500)
    shoot(page, study, "desktop_hero")
    if study.clips["film"] in have:
        report.check("hero film plays by itself", hero_plays(page, study))
    scroll_through(page)
    report.check("no horizontal overflow", overflow(page) == 0, f"{overflow(page)} px")
    check_layout(page, report, study)
    for width, height in ((1920, 1080), (1440, 900)):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_timeout(200)
        check_whole(page, report, study, "every picture and clip", have)
        check_hero_clear(page, report, study)
    for name, selector in (("physics", "#physics"), ("chart", ".chart"), ("heldout", ".three"), ("ratchet", ".ratchet"), ("how", "#how")):
        shoot(page, study, f"desktop_{name}", selector)
    check_no_leftovers(page, report, study)
    check_headlines(page, report, study)
    check_commands(page, report, study)
    shoot(page, study, "desktop_console", ".console")
    check_lightbox(page, report, study, pending)
    images = page.evaluate(
        "[...document.images].filter(i => i.checkVisibility()).map(i => [i.getAttribute('src') || '', i.naturalWidth])"
    )
    broken = [src for src, width in images if not width and src.removeprefix("media/") not in pending]
    report.check("every image loads", len(images) > 12 and not broken, broken or f"{len(images)} images")


def part_passes(study, open_page, report, have, pending):
    page = open_page(address(study))
    scroll_through(page)
    check_stage(page, report, study, have)
    check_wipe(page, report, study)
    page.click(f"{scope(study)} .stage-deck [data-jump='{study.still}']")
    page.click(f"{scope(study)} .source .files button")
    shoot(page, study, "desktop_code_to_screen", ".stage-deck")


def part_edits(study, open_page, report, have, pending):
    page = open_page(address(study))
    scroll_through(page)
    check_edits(page, report, study, have)
    shoot(page, study, "desktop_edits", ".edit-deck")
    shoot(page, study, "desktop_edit_note", ".note")


# A clip can load, seek and report the right time while showing nothing, so look at the pixels.
WATCH_CLIP = """async ([clip, still, frame]) => {
    const canvas = Object.assign(document.createElement('canvas'), { width: 64, height: 36 });
    const pen = canvas.getContext('2d', { willReadFrequently: true });
    pen.imageSmoothingQuality = 'high';  // the still and the clip differ in size, so cheap scaling reads as error
    const halfway = Object.assign(document.createElement('canvas'), { width: 960, height: 540 }), brush = halfway.getContext('2d');
    brush.imageSmoothingQuality = 'high';
    const pixels = source => {
        brush.drawImage(source, 0, 0, 960, 540);  // then both shrink from one size, by one filter
        pen.drawImage(halfway, 0, 0, 64, 36);
        return pen.getImageData(0, 0, 64, 36).data;
    };
    const video = Object.assign(document.createElement('video'), { muted: true, preload: 'auto', src: clip });
    await new Promise((done, fail) => { video.onloadeddata = done; video.onerror = () => fail(new Error(clip)); });
    const picture = Object.assign(new Image(), { src: still });
    await picture.decode();
    const wanted = pixels(picture), black = [];
    const apart = [];
    for (let n = 0; n < 72; n++) {
        const landed = new Promise((done, fail) => {
            video.onseeked = done;
            setTimeout(() => fail(new Error(`${clip} never reached frame ${n}`)), 15000);  // fail, do not hang
        });
        video.currentTime = (n + .5) / 24;
        await landed;
        const seen = pixels(video);
        if (Math.max(...seen.filter((_, i) => i % 4 < 3)) < 24) black.push(n);
        apart.push(seen.reduce((sum, v, i) => sum + Math.abs(v - wanted[i]), 0) / (64 * 36 * 3));
    }
    return { black, apart: apart[frame], closest: apart.indexOf(Math.min(...apart)), length: video.duration };
}"""


def spans(numbers):
    """[18, 19, 20, 48] reads as 18-20, 48."""
    runs = []
    for n in numbers:
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ", ".join(f"{a}-{b}" if b > a else f"{a}" for a, b in runs)


def part_clips(study, open_page, report, have, pending):
    page = open_page(address(study))
    base = page_data()[study.id]["edits"][0]["id"]
    for name, clip in study.clips.items():
        if clip not in have or name == base:  # the first edit is the film pass
            continue
        shot = f"{base}_{name}" if name in ("scene", "materials", "film") else f"{name}_film"
        still = f"media/{study.folder}stills/{shot}_{study.still}.png"
        seen = page.evaluate(WATCH_CLIP, [f"media/{clip}", still, study.still])
        report.check(f"{clip} has a picture in all 72 frames", not seen["black"], f"black: {spans(seen['black'])}" if seen["black"] else "")
        ok = seen["apart"] < 4 and seen["closest"] == study.still and abs(seen["length"] - 3) < 0.01
        report.check(f"{clip} shows the approved frame {study.still}", ok, f"differs by {seen['apart']:.1f} of 255, closest {seen['closest']}")


def part_small(name, width, height, study, open_page, report, have, pending):
    page = open_page(address(study), viewport={"width": width, "height": height}, has_touch=True, device_scale_factor=2)
    page.wait_for_timeout(900)
    shoot(page, study, f"{name}_hero")
    scroll_through(page)
    check_layout(page, report, study)
    check_whole(page, report, study, "every picture and clip", have)
    check_hero_clear(page, report, study)
    check_lightbox(page, report, study, pending)
    last = page_data()[study.id]["edits"][-1]["id"]
    for button in ("[data-show='film']", ".compare", f"[data-show='{last}']", ".whole"):
        page.locator(f"{scope(study)} {button}").click()
    page.wait_for_timeout(200)
    check_whole(page, report, study, "every picture and clip, with the wipe open,", have)
    report.check(f"no horizontal overflow at {width} x {height}", overflow(page) == 0, f"{overflow(page)} px")
    small = page.eval_on_selector_all(".studies a", "all => all.map(a => Math.round(a.getBoundingClientRect().height))")
    if width < 740:
        report.check("study links are easy to tap", min(small) >= 42, f"{min(small)} px")
    for section in ("screen", "edits", "physics", "how"):
        shoot(page, study, f"{name}_{section}", f"#{section}")


def part_switch(open_page, report, have, pending):
    """Round and round the studies, from states chosen to leave something behind."""
    page = open_page("showcase/index.html")
    asked = []
    page.on("request", lambda r: asked.append(r.url))
    page.reload()
    page.wait_for_timeout(700)
    report.check("clean address opens Votive Dew", page.evaluate("document.documentElement.dataset.study") == "votive_dew")
    hidden = [url for url in asked if "/media/" in url and owner(url.split("/media/")[1]) is not VOTIVE]
    report.check("a hidden study loads nothing", not hidden, hidden[:3] or 0)

    first = f"{scope(VOTIVE)} "
    page.click(f"{first}.stage-deck [data-show='film']")
    page.click(f"{first}.stage-deck .compare")
    page.click(f"{first}.edit-deck [data-show='05_mechanical_brass']")
    page.click(f"{first}.note .whole")

    def go(study):
        page.click(f".studies [data-open='{study.id}']")
        page.wait_for_timeout(1200)

    state = """() => {
        const src = [...document.querySelectorAll('video')].filter(v => v.hasAttribute('src'));
        return { loaded: src.map(v => v.closest('[data-for]').dataset.for), top: document.querySelector('#physics').getBoundingClientRect().top };
    }"""
    for study in OTHERS:
        scroll_to(page, "#physics")
        before = page.evaluate(state)["top"]
        go(study)
        after = page.evaluate(state)
        moved = after["top"] - before
        report.check(f"switching to {study.title} keeps the visitor's place", abs(moved) < 2, f"{moved:.0f} px")
        report.check(f"address names {study.title}", page.url.endswith(f"?study={study.id}"), page.url.split("/", 3)[3])
        report.check(f"only {study.title} holds clips", set(after["loaded"]) <= {study.id}, len(after["loaded"]))
        check_no_leftovers(page, report, study)
        said = page.text_content("#announce")
        report.check(f"switch to {study.title} is announced", said == f"Now showing Study {study.number}, {study.title}", said)
        page.reload()
        page.wait_for_timeout(500)
        kept = page.get_attribute(".studies a[aria-current]", "data-open") == study.id
        report.check(f"a reload stays on {study.title}", kept and page.title() == f"{study.title} · Code to Worlds")
    page.evaluate("scrollTo({ top: 0, behavior: 'instant' })")

    go(VOTIVE)
    report.check("address is clean again", page.url.endswith("showcase/index.html"), page.url.split("/", 3)[3])
    if VOTIVE.clips["film"] in have:
        report.check("hero film restarts after a round trip", hero_plays(page, VOTIVE))
    page.click(f"{first}.stage-deck [data-jump='54']")
    page.click(f"{first}.stage-deck [data-show='film']")
    page.click(f"{first}.stage-deck .compare")
    page.click(f"{first}.edit-deck [data-show='05_mechanical_brass']")
    page.click(f"{first}.note .whole")
    for study in OTHERS:
        go(study)
        if study.clips["film"] in have:
            page.evaluate("scrollTo({ top: 0, behavior: 'instant' })")
            report.check(f"{study.title} hero film plays after a switch", hero_plays(page, study))
    page.click(".studies [data-open='votive_dew']")
    reset = page.evaluate(
        """scope => {
            const at = s => document.querySelector(scope + s);
            return [at(' .stage-deck').dataset.active, at(' .stage-deck').dataset.compare, at(' .source').dataset.file,
                    at(' .note').dataset.edit, at(' .whole').getAttribute('aria-pressed'), +at(' .edit-deck').dataset.frame < 24];
        }""",
        scope(VOTIVE),
    )
    report.check("decks return to their opening state", reset == ["scene", "false", "physics/solver.py", "01_dawn_mist", "false", True], reset)

    for _ in range(6):  # faster than any clip can load
        for study in (*OTHERS, VOTIVE):
            page.click(f".studies [data-open='{study.id}']")
    page.wait_for_timeout(800)
    page.locator(f"{first}.stage-deck").scroll_into_view_if_needed()
    page.click(f"{first}.stage-deck [data-jump='38']")
    rests = clip_rests_at(page, f"{first}.stage-deck", 38)
    alone = set(page.evaluate(state)["loaded"]) == {VOTIVE.id}
    report.check("clips still load and seek after rapid switching", rests and alone)
    check_no_leftovers(page, report, VOTIVE)

    showing = lambda: page.evaluate("document.documentElement.dataset.study")
    for study in OTHERS:
        page.evaluate("id => { location.hash = 'study=' + id; }", study.id)
        page.wait_for_timeout(300)
        report.check(f"a #study={study.id} link switches in place", showing() == study.id)
    # The link at the foot of each study leads on to the next, and from the last to the first.
    for study in STUDIES.values():
        page.click(".onward:visible")
        page.wait_for_timeout(300)
        landed = page.evaluate("[scrollY, document.documentElement.dataset.study]")
        report.check(f"next study opens {study.title} at its top", landed == [0, study.id], landed)
    page.focus(".mark")
    for study in STUDIES.values():  # Tab walks along the study links, and Enter opens the one it is on
        page.keyboard.press("Tab")
        page.keyboard.press("Enter")
        page.wait_for_timeout(300)
        report.check(f"keyboard opens {study.title}", showing() == study.id)


# Either side of every width where the bar changes shape, and the common screens between them.
WIDTHS = (
    *(1920, 1680, 1600, 1536, 1535, 1500, 1440, 1439, 1366, 1280, 1100, 1041, 1040, 1024, 961, 960),
    *(820, 768, 740, 641, 640, 601, 600, 540, 481, 480, 461, 460, 430, 390, 375, 360, 359, 320),
)
BAR = """() => {
    const boxes = [...document.querySelector('.bar .wrap').children].filter(n => n.checkVisibility()).map(n => n.getBoundingClientRect());
    const bar = document.querySelector('.bar').getBoundingClientRect(), names = [...document.querySelectorAll('.studies a')];
    return {
        clash: boxes.some((a, i) => a.right > innerWidth || a.top < bar.top || a.bottom > bar.bottom || boxes.slice(i + 1).some(b => a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1)),
        short: names.some(a => a.offsetHeight < 40),
        cut: names.length !== 5 || names.some(a => {
            const link = a.getBoundingClientRect(), text = document.createRange();
            text.selectNodeContents(a);
            const said = text.getBoundingClientRect();
            return a.scrollWidth > a.clientWidth || a.scrollHeight > a.clientHeight || link.right > innerWidth
                || said.left < link.left || said.right > link.right || said.top < link.top || said.bottom > link.bottom;
        }),
        over: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        crowd: [...document.querySelectorAll('.rail b')].some(b => b.checkVisibility() && b.scrollWidth > b.clientWidth),
    };
}"""


def part_widths(open_page, report, have, pending):
    """The top bar, the edit names and the page edge, for every study at every width."""
    page = open_page("showcase/index.html")
    found = {"clash": [], "short": [], "cut": [], "over": [], "crowd": []}
    for study in STUDIES.values():
        page.click(f".studies [data-open='{study.id}']")
        for width in WIDTHS:
            page.set_viewport_size({"width": width, "height": 800})
            for fault, seen in page.evaluate(BAR).items():
                found[fault] += [f"{study.number} at {width}"] * bool(seen)
    tried = f"{len(WIDTHS)} widths, {len(STUDIES)} studies"
    report.check("top bar fits from 1920 down to 320 px", not found["clash"], found["clash"] or tried)
    report.check("study links are at least 40 px tall at every width", not found["short"], found["short"] or tried)
    report.check("study names are never cut off", not found["cut"], found["cut"] or tried)
    report.check("no horizontal overflow at any width", not found["over"], found["over"] or tried)
    report.check("no edit name runs into the next one", not found["crowd"], found["crowd"] or tried)


def part_disk(open_page, report, have, pending):
    """Opened straight from the folder, as a visitor who cloned the repository would."""
    page = open_page(None)
    for study in (*STUDIES.values(), VOTIVE):
        page.click(f".studies [data-open='{study.id}']")
        page.wait_for_timeout(300)
        page.reload()
        shown = page.evaluate("document.documentElement.dataset.study")
        report.check(f"{study.title} opens and survives a reload without a server", shown == study.id, page.url.split("/showcase/")[1])
        deck = f"{scope(study)} .edit-deck"
        page.fill(f"{deck} input[type=range]", str(study.still))
        for edit in (page_data()[study.id]["edits"][n]["id"] for n in study.offline):
            page.click(f"{deck} [data-show='{edit}']")
            page.wait_for_selector(f"{deck} .layer.on[data-clip='{edit}']")
            report.check(f"{edit} opens without a server", page.get_attribute(f"{scope(study)} .note", "data-edit") == edit)
            if study.clips[edit] in have:
                report.check(f"{edit} loads and seeks without a server", clip_rests_at(page, deck, study.still))


PARTS = {"switch": part_switch, "widths": part_widths, "disk": part_disk}
for _study in STUDIES.values():
    _number = _study.number
    PARTS |= {
        f"{_number} overview": partial(part_overview, _study),
        f"{_number} passes": partial(part_passes, _study),
        f"{_number} edits": partial(part_edits, _study),
        f"{_number} clips": partial(part_clips, _study),
        f"{_number} mobile": partial(part_small, "mobile", 390, 844, _study),
        f"{_number} tablet": partial(part_small, "tablet", 820, 1180, _study),
    }


def run_part(name, root, base, have, pending, flags=()):
    from playwright.sync_api import sync_playwright

    report, began = Report(name), perf_counter()
    with sync_playwright() as play:
        browser = play.chromium.launch(channel="chrome", args=list(flags))
        watched = []

        def open_page(path, **options):
            page = browser.new_page(**{"viewport": {"width": 1440, "height": 900}, **options})
            watched.append(watch(page, base if path is not None else "file:", pending))
            page.goto(base + path if path is not None else (root / "showcase" / "index.html").as_uri())
            return page

        try:
            PARTS[name](open_page, report, have, pending)
        except Exception as error:  # one stuck part must not hide the results of the others
            report.check("finished", False, " ".join(str(error).split())[:300])
        problems, outside = ([x for pair in watched for x in pair[k]] for k in (0, 1))
        report.check("no console or page errors", not problems, problems[:3] or 0)
        report.check("nothing is requested from another host", not outside, outside[:3] or 0)
        browser.close()
    report.seconds = perf_counter() - began
    return report


def run(root, allow_pending, only, flags=()):
    global SHOTS
    SHOTS = root / "verify" / "renders" / "showcase_check"
    SHOTS.mkdir(parents=True, exist_ok=True)
    media = root / "showcase" / "media"
    pending = [name for name in MEDIA if not finished(media / name)]
    have = set(MEDIA) - set(pending)
    data = Report("data")
    embedded = json.loads(BLOCK.search((root / "showcase" / "index.html").read_text())[2])
    for study in STUDIES.values():
        same = embedded.get(study.id) == page_data()[study.id]
        data.check(f"page quotes {study.title} exactly", same, "else run --sync")
    check_celadon_camera(data)
    check_scarab_camera(data)
    check_flume_camera(data)

    parts = [name for name in PARTS if only in name]
    server = Server(("127.0.0.1", 0), partial(RangeHandler, directory=str(root)))
    Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/"
    queue = sorted(parts, key=lambda name: "clips" not in name)  # the longest parts start first
    with ThreadPoolExecutor(4) as pool:
        done = dict(zip(queue, pool.map(lambda name: run_part(name, root, base, have, pending, flags), queue)))
    reports = [data, *(done[name] for name in parts)]
    server.shutdown()

    lines, failed = ([x for r in reports for x in getattr(r, key)] for key in ("lines", "failed"))
    print("\n".join(lines))
    print(f"\n{len(lines) - len(failed)}/{len(lines)} checks passed. Screenshots: {SHOTS.relative_to(root)}")
    print("Seconds: " + ", ".join(f"{r.part} {r.seconds:.0f}" for r in reports[1:]))
    for name in pending:
        print(f"PENDING  showcase/media/{name} is not finished on disk, so it was not checked")
    if failed:
        print("FAILED   " + "\n         ".join(failed))
    return bool(failed) or (bool(pending) and not allow_pending)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sync", action="store_true", help="rewrite the data block in index.html and stop")
    parser.add_argument("--allow-pending", action="store_true", help="exit 0 even if some media is not rendered yet")
    parser.add_argument("--only", default="", help="run only the parts whose name contains this, such as '05' or 'mobile'")
    parser.add_argument("--no-gpu", action="store_true", help="draw on the CPU, so a render in progress keeps the GPU")
    parser.add_argument("--root", type=Path, default=ROOT, help="site root to serve, for testing a copy")
    args = parser.parse_args()
    if args.sync:
        sync(ROOT / "showcase" / "index.html")
    else:
        flags = ["--disable-gpu"] if args.no_gpu else []
        sys.exit(run(args.root.resolve(), args.allow_pending, args.only, flags))
