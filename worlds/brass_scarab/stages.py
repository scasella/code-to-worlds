"""Applies one of three synchronized stages on top of a built, edited world.

The stage is always the last layer. It owns lights, world, visibility and the
grade, and never changes geometry, physics or the camera.

The primitives that every world shares live in `engine.stage_runner`.
"""

from math import pi

from engine.shader_graph import material
from engine.stage_runner import GRADE, STAGES, attach_bloom, configure_shutter, hide_roles

from .geometry.environment import STEP_X, WIDTH
from .physics import SCENE_SCALE

AIRBORNE = {"mote", "weather"}  # nothing that floats belongs in a picture used as evidence
HIDDEN = {
    "scene": AIRBORNE | {"backdrop_rock", "litter"},
    "materials": AIRBORNE | {"backdrop_rock"},
    "film": set(),
}
# A sharp lens would show the far ledges as the coarse solids they are.
FROZEN = AIRBORNE | {"backdrop_rock"}

# Matte clay and ink colour by material role, scene-linear.
CLAY = {
    "carapace": ((0.660, 0.500, 0.330), (0.120, 0.052, 0.022)),
    "leg": ((0.430, 0.300, 0.200), (0.085, 0.040, 0.020)),
    "joint": ((0.560, 0.270, 0.120), (0.130, 0.040, 0.012)),
    "antenna": ((0.560, 0.330, 0.150), (0.130, 0.050, 0.014)),
    "terrain": ((0.105, 0.112, 0.124), (0.460, 0.485, 0.520)),
    "moss": ((0.150, 0.165, 0.140), None),
}
BRACKET = (0.900, 0.520, 0.110)  # gold: where the 6 mm chamfer starts and ends
AMBER = (0.920, 0.190, 0.004)
LOADED_N = 0.02  # the certificate's own threshold for a loaded stance
FULL_N = 0.20  # the load that fills the gauge
TRIPODS = (("FL", "RL", "MR"), ("FR", "ML", "RR"))  # each counterclockwise from above


def _line(g, coordinate, half_width):
    """1 on the integer lines of `coordinate`, with a soft edge."""
    return g.span(g.math("PINGPONG", coordinate, 0.5), half_width * 1.35, half_width * 0.65)


def _cage(g, role):
    """Rings and meridians in the part's own frame, so the wire is welded to it.

    The sculpt has a vertex every quarter millimetre. Its true wireframe is finer
    than a pixel, so this is a coarser one that lies on the same surface.
    """
    x, y, z = g.xyz(g.attr("rest", "Vector"))
    body = role == "carapace"
    pitch, count = (0.25, 28) if body else (0.15, 10)
    rings = _line(g, g.math("DIVIDE", x, pitch), 0.045 if body else 0.07)
    turn = g.times(g.math("ARCTAN2", y, z), count / (2 * pi))
    wire = g.math("MAXIMUM", rings, g.times(_line(g, turn, 0.05), 0.85))
    if body:
        wire = g.math("MAXIMUM", wire, g.span(g.attr("seam_mask"), 0.35, 0.75))
    return g.times(wire, 0.80)


def _metric(g):
    """A 10 mm grid ruled on the slate, and on its cut section in the side view."""
    x, y, z = g.xyz(g.attr("rest", "Vector"))
    facing = g.add("NewGeometry", out="True Normal")
    upright = g.span(g.math("ABSOLUTE", g.xyz(facing)[2]), 0.30, 0.20)
    # The section lies on a whole y, so there the second ruling has to count depth.
    down = g.math("MULTIPLY_ADD", g.math("SUBTRACT", z, y), upright, y)
    return g.times(g.math("MAXIMUM", _line(g, x, 0.020), _line(g, down, 0.020)), 0.50)


def _brackets(g):
    x, _, _ = g.xyz(g.attr("rest", "Vector"))
    ends = [STEP_X * SCENE_SCALE, (STEP_X + WIDTH) * SCENE_SCALE]
    marks = [g.math("ABSOLUTE", g.math("SUBTRACT", x, end)) for end in ends]
    return g.span(g.math("MINIMUM", *marks), 0.052, 0.026)


def _property(g, name, out):
    return g.add("Attribute", attribute_type="OBJECT", attribute_name=name, out=out)


def _footing(g):
    """Drape each tripod's support triangle over the slate while all its feet bear.

    A disc under every loaded pad grows with its force. The stage writes `pad_XX`,
    the certified x, y and load, on the terrain before each frame.
    """
    x, y, _ = g.xyz(g.attr("rest", "Vector"))
    pads = {leg: g.xyz(_property(g, f"pad_{leg}", "Vector")) for leg in sum(TRIPODS, ())}
    ink = 0.0
    for px, py, load in pads.values():
        dx, dy = g.math("SUBTRACT", x, px), g.math("SUBTRACT", y, py)
        away = g.math("SQRT", g.math("MULTIPLY_ADD", dx, dx, g.times(dy, dy)))
        reach = g.times(g.math("SQRT", load), 0.95)
        disc = g.span(g.math("SUBTRACT", away, reach), 0.02, -0.02, 0.0, 0.9)
        ink = g.math("MAXIMUM", ink, g.times(disc, g.math("GREATER_THAN", load, LOADED_N)))
    for legs in TRIPODS:
        corners = [pads[leg] for leg in legs]
        inside = 1e3  # distance to the nearest side, positive within
        for (ax, ay, _), (bx, by, _) in zip(corners, corners[1:] + corners[:1]):
            ex, ey = g.math("SUBTRACT", bx, ax), g.math("SUBTRACT", by, ay)
            turn = g.math(
                "SUBTRACT",
                g.times(ex, g.math("SUBTRACT", y, ay)),
                g.times(ey, g.math("SUBTRACT", x, ax)),
            )
            side = g.math("SQRT", g.math("MULTIPLY_ADD", ex, ex, g.times(ey, ey)))
            inside = g.math("MINIMUM", inside, g.math("DIVIDE", turn, side))
        least = g.math("MINIMUM", g.math("MINIMUM", corners[0][2], corners[1][2]), corners[2][2])
        sheet = g.times(g.span(inside, -0.02, 0.02), g.span(inside, 0.09, 0.05, 0.13, 0.85))
        ink = g.math("MAXIMUM", ink, g.times(sheet, g.math("GREATER_THAN", least, LOADED_N)))
    return ink


def _gauge(g):
    """Amber rises from the pad up the shin with the certified ground reaction."""
    load = _property(g, "load_n", "Fac")
    level = g.span(load, 0.0, FULL_N, 0.76, 0.34)
    lit = g.math("GREATER_THAN", load, LOADED_N)
    return g.times(lit, g.span(g.math("SUBTRACT", g.attr("u_seg"), level), 0.0, 0.02))


def _clay(role):
    """Ink is light, not paint, so it never shades and stays the same in every view."""
    mat, g = material(f"Clay_{role}")
    body, ink = CLAY[role]
    face = g.add("BsdfPrincipled", {"Base Color": body, "Roughness": 0.9, "Specular IOR Level": 0.2})
    if ink:
        wire = _metric(g) if role == "terrain" else _cage(g, role)
        face = g.blend(wire, face, g.add("Emission", {"Color": ink}))
    amber = g.add("Emission", {"Color": AMBER, "Strength": 0.9})
    if role == "terrain":
        face = g.blend(_footing(g), face, amber)
        face = g.blend(_brackets(g), face, g.add("Emission", {"Color": BRACKET}))
    if role == "leg":
        face = g.blend(_gauge(g), face, amber)
    mat.cycles.emission_sampling = "NONE"
    g.surface(face)
    return mat


def _show_loads(ctx, frame):
    slate = ctx.environment["Slate_Terrain"]
    for foot in frame["feet"]:
        x, y, _ = foot["center_m"]
        tibia = ctx.scarab[f"Leg_{foot['leg']}_Tibia"]
        tibia["load_n"] = foot["normal_n"]
        slate[f"pad_{foot['leg']}"] = (x * SCENE_SCALE, y * SCENE_SCALE, foot["normal_n"])
        tibia.update_tag()
    slate.update_tag()


def _scene(ctx, rig):
    """Evidence, not beauty: clay, wire, a metric slate and the live load on each foot.

    Depth of field and motion blur are off in every view, so a soft edge in the
    picture is never mistaken for one in the mesh.
    """
    for role in CLAY:
        ctx.paint(role, _clay(role))
    ctx.on_frame.append(_show_loads)
    rig.clay_rig(ctx)
    ctx.scene.camera.data.dof.use_dof = False
    configure_shutter(ctx.scene, 0.0)
    ctx.scene.view_settings.look = GRADE


def _materials(ctx, rig):
    """The edit's own surfaces under neutral panels, on a plain dark bench."""
    from .materials.shaders import slate_material

    plain = dict(dark=(0.0100,) * 3, light=(0.0150,) * 3, edge=(0.0260,) * 3, bedding=0.0, mossy=0.0)
    ctx.paint("terrain", slate_material("Studio_Bench", relief=0.25, wet=0.30, film=0.30, **plain))
    rig.studio_rig(ctx)
    configure_shutter(ctx.scene, ctx.look.shutter)
    ctx.scene.view_settings.look = GRADE


def _film(ctx, rig):
    """The finished picture, in the light, grade and exposure of the edit's look."""
    ctx.scene.cycles.adaptive_threshold = 0.02
    rig.film_rig(ctx, ctx.look)
    configure_shutter(ctx.scene, ctx.look.shutter)
    ctx.scene.view_settings.look = ctx.look.grade
    ctx.scene.view_settings.exposure = ctx.look.exposure
    attach_bloom(ctx.scene, ctx.look.bloom)


def apply_stage(ctx, stage, view):
    """`view` is the camera's `View`. A frozen one is evidence: clear air, empty distance."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}. Choose from {STAGES}")
    from .lighting import rig

    hide_roles(ctx, HIDDEN[stage] | set(view.hides) | (FROZEN if view.frozen else set()))
    {"scene": _scene, "materials": _materials, "film": _film}[stage](ctx, rig)
