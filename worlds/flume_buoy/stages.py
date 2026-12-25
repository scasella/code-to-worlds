"""Applies one of three synchronized stages on top of a built, edited world.

The stage is always the last layer. It owns lights, world, visibility and the
grade, and never changes geometry, physics or the camera.

The primitives that every world shares live in `engine.stage_runner`.
"""

import numpy as np

from engine.shader_graph import material
from engine.stage_runner import GRADE, STAGES, attach_bloom, configure_shutter, hide_roles

from .physics import SCENE_SCALE, buoy_sdf_local
from .physics.solver import rotation

AIRBORNE = {"mote", "weather"}  # nothing that floats belongs in a picture used as evidence
HIDDEN = {
    "scene": AIRBORNE | {"backdrop", "glass_front"},
    "materials": AIRBORNE | {"backdrop", "fluid_particles"},
    "film": {"fluid_particles"},
}
FROZEN = {"mote", "backdrop"}  # a sharp lens would show the wall for the plain slats it is

# Matte clay by material role, scene-linear.
CLAY = {
    "buoy_wood": (0.560, 0.225, 0.085),
    "buoy_brass": (0.640, 0.430, 0.170),
    "buoy_lens": (0.780, 0.660, 0.400),
    "plinth": (0.060, 0.066, 0.076),
    "brass_frame": (0.400, 0.290, 0.150),
    "gate": (0.480, 0.350, 0.180),
    "glass_back": (0.026, 0.036, 0.050),
    "glass_end": (0.032, 0.044, 0.060),
}
GOLD = (1.000, 0.560, 0.110)  # the etched scale
WATERLINE = (1.000, 0.230, 0.020)  # amber-red: the level Archimedes asks for
CALM, FAST = (0.030, 0.085, 0.190), (0.040, 0.900, 1.000)
LEVEL = "waterline_bu"  # scene property: height of that level, rewritten every frame


def _line(g, x, at, half_width):
    return g.span(g.math("ABSOLUTE", g.math("SUBTRACT", x, at)), 1.35 * half_width, 0.65 * half_width)


def _height(g):
    return g.xyz(g.add("NewGeometry", out="Position"))


def _level(g):
    return g.add("Attribute", attribute_type="VIEW_LAYER", attribute_name=LEVEL, out="Fac")


def _clay(role):
    """Ink is light, not paint, so it never shades and stays the same in every view."""
    mat, g = material(f"Clay_{role}")
    face = g.add("BsdfPrincipled", {"Base Color": CLAY[role], "Roughness": 0.9, "Specular IOR Level": 0.2})
    x, y, z = _height(g)
    if role in ("glass_back", "glass_end"):
        along = x if role == "glass_back" else y
        ruled = g.math(
            "MAXIMUM", *(_line(g, g.math("PINGPONG", axis, 0.5), 0.0, 0.014) for axis in (along, z))
        )
        face = g.blend(g.times(ruled, 0.55), face, g.add("Emission", {"Color": (0.075, 0.115, 0.150)}))
        etched = g.span(g.attr("ruler_mask"), 0.35, 0.65)
        face = g.blend(etched, face, g.add("Emission", {"Color": GOLD, "Strength": 0.9}))
        dash = g.span(g.math("PINGPONG", along, 0.20), 0.045, 0.060)
        level = g.times(_line(g, z, _level(g), 0.026), dash)
        face = g.blend(level, face, g.add("Emission", {"Color": WATERLINE, "Strength": 1.3}))
    if role in ("buoy_wood", "buoy_brass"):
        level = _line(g, z, _level(g), 0.030)
        face = g.blend(level, face, g.add("Emission", {"Color": WATERLINE, "Strength": 1.5}))
    mat.cycles.emission_sampling = "NONE"
    g.surface(face)
    return mat


def _particle():
    """Each certified particle, from deep slate at rest to cyan in the bore."""
    mat, g = material("Clay_fluid_particles")
    fast = g.span(g.attr("fluid_speed"), 0.06, 0.38)
    tone = g.mix(fast, CALM, FAST)
    keys = {
        "Base Color": tone,
        "Roughness": 0.6,
        "Emission Color": tone,
        "Emission Strength": g.span(fast, 0.0, 1.0, 0.45, 1.0),
    }
    g.surface(g.add("BsdfPrincipled", keys))
    mat.cycles.emission_sampling = "NONE"
    return mat


def _shell():
    """The reconstructed surface as its own true wire, over the particles it came from.

    Only the layer nearest the lens is drawn. The far walls of a clear body
    would lay three more nets behind the first.
    """
    mat, g = material("Clay_fluid_surface")
    first = g.math("LESS_THAN", g.add("LightPath", out="Transparent Depth"), 0.5)
    seen = g.times(first, g.add("LightPath", out="Is Camera Ray"))
    wire = g.add("Wireframe", {"Size": 0.55}, use_pixel_size=True)
    fast = g.span(g.attr("fluid_speed"), 0.06, 0.38)
    ink = g.add("Emission", {"Color": g.mix(fast, (0.075, 0.210, 0.330), (0.180, 0.900, 1.000))})
    grazing = g.span(g.add("LayerWeight", {"Blend": 0.5}, out="Facing"), 0.72, 1.0, 0.0, 0.40)
    film = g.math("MAXIMUM", grazing, 0.07)
    body = g.add("Emission", {"Color": g.mix(fast, (0.030, 0.095, 0.160), (0.080, 0.420, 0.520))})
    sheet = g.blend(film, g.add("BsdfTransparent"), body)
    sheet = g.blend(g.times(wire, 0.62), sheet, ink)
    g.surface(g.blend(seen, g.add("BsdfTransparent"), sheet))
    mat.cycles.emission_sampling = "NONE"
    return mat


def _still_waterline(trace):
    """The level that still water would need to carry the buoy in its present pose.

    Archimedes fixes the submerged share of the hull at its mass over that of
    the water it could displace. Tilt the hull and the plane that cuts off that
    share moves with it, so the line is recomputed from the pose every frame.
    Where the real surface stands above it, the wave is pushing the buoy up.
    """
    axes = (
        np.linspace(-0.0092, 0.0092, 62),
        np.linspace(-0.0067, 0.0067, 46),
        np.linspace(-0.0066, 0.0136, 68),
    )
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    solid = grid[buoy_sdf_local(grid) < 0]
    share = trace["buoy"]["mass_kg"] / trace["params"]["rho_0"] / trace["buoy"]["volume_m3"]

    def follow(ctx, frame):
        heights = frame["pos_m"][2] + solid @ rotation(frame["quat_wxyz"])[2]
        ctx.scene[LEVEL] = float(np.quantile(heights, share)) * SCENE_SCALE

    return follow


def _scene(ctx, rig):
    """Evidence, not beauty: clay, wire, the certified particles and a metric wall.

    Depth of field and motion blur are off in every view, so a soft edge in the
    picture is never mistaken for one in the mesh.
    """
    for role in CLAY:
        ctx.paint(role, _clay(role))
    ctx.paint("fluid_particles", _particle())
    ctx.paint("fluid_surface", _shell())
    ctx.fluid["Fluid_Surface"].visible_shadow = False
    ctx.on_frame.append(_still_waterline(ctx.trace))
    rig.clay_rig(ctx)
    ctx.scene.camera.data.dof.use_dof = False
    configure_shutter(ctx.scene, 0.0)
    ctx.scene.view_settings.look = GRADE


def _materials(ctx, rig):
    """The edit's own surfaces under neutral panels, before a charcoal sweep."""
    rig.studio_rig(ctx, ctx.look)
    configure_shutter(ctx.scene, ctx.look.shutter)
    ctx.scene.view_settings.look = GRADE


def _film(ctx, rig):
    """The finished picture, in the light, grade and exposure of the edit's look."""
    ctx.scene.cycles.adaptive_threshold = 0.02
    rig.film_rig(ctx, ctx.look, frozen=ctx.frozen)
    configure_shutter(ctx.scene, ctx.look.shutter)
    ctx.scene.view_settings.look = ctx.look.grade
    ctx.scene.view_settings.exposure = ctx.look.exposure
    attach_bloom(ctx.scene, ctx.look.bloom)


def apply_stage(ctx, stage, view):
    """`view` is the camera's `View`. A frozen one is evidence: clear air, empty distance."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}. Choose from {STAGES}")
    from .lighting import rig

    ctx.frozen, ctx.plate = view.frozen, view.plate
    {"scene": _scene, "materials": _materials, "film": _film}[stage](ctx, rig)
    # Last, because a rig may bring weather of its own.
    hide_roles(ctx, HIDDEN[stage] | set(view.hides) | (FROZEN if view.frozen else set()))
