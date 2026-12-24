"""Applies one of three synchronized stages on top of a built, edited world.

The stage is always the last layer. It owns lights, world, visibility and the
grade, and never changes geometry, physics or the camera.
"""

import numpy as np

STAGES = ("scene", "materials", "film")
GRADE = "AgX - Medium High Contrast"

# Matte clay and wire colour by material role, scene-linear.
CLAY = {
    "scarf": ((0.800, 0.665, 0.610), (0.780, 0.012, 0.022)),
    "tassel": ((0.780, 0.030, 0.035), (0.780, 0.012, 0.022)),
    "horn": ((0.560, 0.545, 0.520), (0.016, 0.018, 0.022)),
    "bronze": ((0.430, 0.425, 0.420), (0.016, 0.018, 0.022)),
    "wood": ((0.500, 0.485, 0.465), (0.016, 0.018, 0.022)),
    "stone": ((0.520, 0.525, 0.530), (0.060, 0.066, 0.075)),
    "mountain": ((0.660, 0.710, 0.760), (0.300, 0.345, 0.390)),
    "overlay": ((0.700, 0.780, 0.840), (0.050, 0.240, 0.360)),
}
HIDDEN = {
    "scene": {"valley_mist", "wind_mote", "weather"},
    "materials": {"valley_mist", "wind_mote", "weather", "mountain"},
    "film": set(),
}
# Swept meshes to wire: object, sides per ring, every nth side, every nth ring.
LATTICES = (("Horn_Post", 40, 4, 4), ("Post_Collar", 256, 16, 6), ("Wood_Post", 80, 8, 6))


def _hide(ctx, roles):
    # Snapshot first: writing hide_render rebuilds the live collection cache,
    # which silently ends an iteration over it.
    for obj in list(ctx.collection.all_objects):
        if obj.get("material_role") in roles:
            obj.hide_render = True


def _grid_line(g, coordinate, cells, half_width):
    """1 on the integer lines of `coordinate * cells`, with a soft edge."""
    phase = g.math("PINGPONG", g.times(coordinate, cells), 0.5)
    return g.span(phase, half_width * 1.25, half_width * 0.75)


def _clay(role, wire=None):
    """`wire(g)` returns line coverage. Cycles' own Wireframe node sees only
    triangles, so it would draw a diagonal across every quad."""
    from .materials.graph import material

    mat, g = material(f"Clay_{role}")
    body, ink = CLAY[role]
    matte = g.add("BsdfPrincipled", {"Base Color": body, "Roughness": 0.9, "Specular IOR Level": 0.2})
    if wire:
        matte = g.blend(wire(g), matte, g.add("Emission", {"Color": ink}))
        mat.cycles.emission_sampling = "NONE"
    g.surface(matte)
    return mat


def _solver_grid(g):
    """The 42 x 10 lattice the physics was solved on, in warp and weft."""
    fine = g.math(
        "MAXIMUM",
        _grid_line(g, g.attr("u_warp"), 41.0, 0.050),
        _grid_line(g, g.attr("v_weft"), 9.0, 0.064),
    )
    return g.math("MAXIMUM", fine, g.span(g.attr("edge_mask"), 0.80, 0.88))


def _lattice(g):
    return g.math("MAXIMUM", g.span(g.attr("wire_ring"), 0.17, 0.10), g.span(g.attr("wire_side"), 0.17, 0.10))


def _bake_lattice(obj, sides, every_side, every_ring):
    """Triangle waves over ring and side index, zero on each wired line."""
    from .geometry import attribute

    index = np.arange(len(obj.data.vertices) - 2)
    for name, count, period in (("ring", index // sides, every_ring), ("side", index % sides, every_side)):
        wave = 1 - abs(2 * (count % period) / period - 1)
        attribute(obj.data, f"wire_{name}", np.r_[1.0, wave, 1.0])


def _scene(ctx, rig):
    for name, *steps in LATTICES:
        _bake_lattice(ctx.post[name], *steps)
    wires = {"scarf": _solver_grid} | dict.fromkeys(("horn", "bronze", "wood"), _lattice)
    for role in CLAY:
        ctx.paint(role, _clay(role, wires.get(role)))
    rig.clay_rig(ctx)
    ctx.scene.camera.data.dof.use_dof = False
    ctx.scene.view_settings.look = GRADE


def _materials(ctx, rig):
    rig.studio_rig(ctx)
    _shutter(ctx.scene, ctx.look.shutter)
    ctx.scene.view_settings.look = GRADE


def _film(ctx, rig):
    cycles = ctx.scene.cycles
    cycles.use_light_tree, cycles.volume_bounces = False, 0
    cycles.adaptive_threshold, cycles.denoising_use_gpu = 0.02, True
    rig.film_rig(ctx, ctx.look)
    _shutter(ctx.scene, ctx.look.shutter)
    ctx.scene.view_settings.look = ctx.look.grade
    ctx.scene.view_settings.exposure = ctx.look.exposure
    _bloom(ctx.scene, ctx.look.bloom)


def _shutter(scene, fraction):
    scene.render.use_motion_blur = fraction > 0
    scene.render.motion_blur_shutter = fraction


def _bloom(scene, strength):
    """Halation of a fast lens: a wide, weak glow around true highlights."""
    import bpy

    if not strength:
        return
    tree = bpy.data.node_groups.new("Cinema_Finish", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    layers = tree.nodes.new("CompositorNodeRLayers")
    glare = tree.nodes.new("CompositorNodeGlare")
    settings = {"Type": "Bloom", "Threshold": 1.0, "Smoothness": 0.6, "Strength": strength, "Size": 0.55}
    for key, value in settings.items():
        glare.inputs[key].default_value = value
    output = tree.nodes.new("NodeGroupOutput")
    tree.links.new(layers.outputs["Image"], glare.inputs["Image"])
    tree.links.new(glare.outputs["Image"], output.inputs["Image"])
    scene.compositing_node_group = tree


def apply_stage(ctx, stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}. Choose from {STAGES}")
    from .lighting import rig

    _hide(ctx, HIDDEN[stage])
    {"scene": _scene, "materials": _materials, "film": _film}[stage](ctx, rig)
