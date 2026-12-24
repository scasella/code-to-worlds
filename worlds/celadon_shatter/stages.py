"""Applies one of three synchronized stages on top of a built, edited world.

The stage is always the last layer. It owns lights, world, visibility and the
grade, and never changes geometry, physics or the camera.

The primitives that every world shares live in `engine.stage_runner`.
"""

from engine.stage_runner import (
    GRADE,
    STAGES,
    attach_bloom as _bloom,
    configure_shutter as _shutter,
    hide_roles as _hide,
)

AIRBORNE = {"dust_mote", "weather"}  # scenery that could pass for debris

# Matte clay and ink colour by material role, scene-linear.
CLAY = {
    "vessel": ((0.690, 0.735, 0.700), (0.000, 0.175, 0.150)),
    "break": ((0.215, 0.120, 0.080), None),
    "splinter": ((0.215, 0.120, 0.080), None),
    "impactor": ((0.700, 0.560, 0.330), (0.260, 0.110, 0.012)),
    "plinth": ((0.400, 0.415, 0.430), (0.170, 0.185, 0.205)),
    "table": ((0.300, 0.310, 0.325), None),
    "backdrop": ((0.560, 0.590, 0.620), None),
}
HIDDEN = {"scene": AIRBORNE, "materials": AIRBORNE | {"backdrop"}, "film": set()}


def _line(g, coordinate, half_width):
    """1 on the integer lines of `coordinate`, with a soft edge."""
    return g.span(g.math("PINGPONG", coordinate, 0.5), half_width * 1.3, half_width * 0.7)


def _clay(role, wire=None):
    """`wire(g)` returns line coverage, inked as light so it never shades."""
    from .materials.graph import material

    mat, g = material(f"Clay_{role}")
    body, ink = CLAY[role]
    matte = g.add("BsdfPrincipled", {"Base Color": body, "Roughness": 0.9, "Specular IOR Level": 0.2})
    if wire:
        matte = g.blend(wire(g), matte, g.add("Emission", {"Color": ink}))
        mat.cycles.emission_sampling = "NONE"
    g.surface(matte)
    return mat


def _seams(g):
    """A band about 0.8 mm wide on each side of every Voronoi cut."""
    return g.span(g.attr("fracture_edge"), 0.17, 0.10)


def _graticule(g):
    """Meridians and parallels every 22.5 degrees, landing on mesh edges."""
    return g.math(
        "MAXIMUM",
        _line(g, g.times(g.attr("v_lon"), 16.0), 0.045),
        _line(g, g.times(g.attr("u_lat"), 8.0), 0.022),
    )


def _metric(g):
    """The slate top at z = 0, ruled every 5 cm and heavier every 10."""
    x, y, z = g.xyz(g.add("NewGeometry", out="Position"))
    minor = [g.times(_line(g, g.times(c, 2.0), 0.011), 0.45) for c in (x, y)]
    lines = g.math("MAXIMUM", *minor)
    for c in (x, y):
        lines = g.math("MAXIMUM", lines, _line(g, c, 0.010))
    return g.times(lines, g.math("GREATER_THAN", z, -0.001))


# The showcase quotes `_clay`, `_seams`, `_metric` and `apply_stage` together with
# their line numbers, and verify_showcase.py holds the page to both. If one of them
# moves, refresh the page with `python3 verify/verify_showcase.py --sync`.


def _scene(ctx, rig, _frozen):
    """Evidence, not beauty: clay with every crack and edge inked, on a ruled slate.

    Depth of field and motion blur are off in every view, so a soft edge in the
    picture is never mistaken for one in the mesh.
    """
    ctx.paint_vessel(_clay("vessel", _seams), _clay("break"))
    wires = {
        "impactor": _graticule,  # shows the spin of a plain sphere
        "plinth": _metric,  # gives the debris a scale
    }
    for role in CLAY.keys() - {"vessel", "break"}:
        ctx.paint(role, _clay(role, wires.get(role)))
    rig.clay_rig(ctx)
    ctx.scene.camera.data.dof.use_dof = False
    _shutter(ctx.scene, 0.0)
    ctx.scene.view_settings.look = GRADE


def _materials(ctx, rig, _frozen):
    """Glaze, break faces and brass under neutral studio panels.

    The slate becomes a plain dark floor without veins, so its pattern does not
    compete with the glaze.
    """
    from .materials.shaders import stone_material

    floor = dict(dark=(0.0085,) * 3, light=(0.0130,) * 3, veining=0.0, relief=0.3)
    ctx.paint("plinth", stone_material("Studio_Floor", roughness=0.35, wet=0.7, **floor))
    rig.studio_rig(ctx)
    _shutter(ctx.scene, ctx.look.shutter)
    ctx.scene.view_settings.look = GRADE


def _film(ctx, rig, frozen):
    """The finished picture, in the light, grade and exposure of the edit's look.

    `frozen` views keep the skylight out of the wet slate, where it would lie as
    a white panel across the evidence. Their shutter is already closed, because
    `build_world` sets it to 0 in `ctx.look`.
    """
    ctx.scene.cycles.adaptive_threshold = 0.02
    rig.film_rig(ctx, ctx.look, mirrored=not frozen)
    _shutter(ctx.scene, ctx.look.shutter)
    ctx.scene.view_settings.look = ctx.look.grade
    ctx.scene.view_settings.exposure = ctx.look.exposure
    _bloom(ctx.scene, ctx.look.bloom)


def apply_stage(ctx, stage, frozen=False):
    """`frozen` marks a held-out view, where nothing may be mistaken for debris."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}. Choose from {STAGES}")
    from .lighting import rig

    _hide(ctx, HIDDEN[stage] | (AIRBORNE if frozen else set()))
    {"scene": _scene, "materials": _materials, "film": _film}[stage](ctx, rig, frozen)
