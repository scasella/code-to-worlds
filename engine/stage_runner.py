"""Applies one of three synchronized stages on top of a built, edited world.

The stage is always the last layer. It owns lights, world, visibility and the
grade, and never changes geometry, physics or the camera.

The first half is shared: every world's own stages build on it. The clay, cages
and `apply_stage` below it belong to Study 01.
"""

STAGES = ("scene", "materials", "film")
GRADE = "AgX - Medium High Contrast"


def hide_roles(ctx, roles):
    """Keep every object whose `material_role` is in `roles` out of the render."""
    # Snapshot first: writing hide_render rebuilds the live collection cache,
    # which silently ends an iteration over it.
    for obj in list(ctx.collection.all_objects):
        if obj.get("material_role") in roles:
            obj.hide_render = True


def configure_shutter(scene, fraction):
    """Motion blur over `fraction` of a frame. Zero freezes the picture."""
    scene.render.use_motion_blur = fraction > 0
    scene.render.motion_blur_shutter = fraction


def attach_bloom(scene, strength, threshold=1.0, smoothness=0.6, size=0.55):
    """Halation of a fast lens: a wide, weak glow around true highlights."""
    import bpy

    if not strength:
        return
    tree = bpy.data.node_groups.new("Cinema_Finish", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    layers = tree.nodes.new("CompositorNodeRLayers")
    glare = tree.nodes.new("CompositorNodeGlare")
    settings = {
        "Type": "Bloom",
        "Threshold": threshold,
        "Smoothness": smoothness,
        "Strength": strength,
        "Size": size,
    }
    for key, value in settings.items():
        glare.inputs[key].default_value = value
    output = tree.nodes.new("NodeGroupOutput")
    tree.links.new(layers.outputs["Image"], glare.inputs["Image"])
    tree.links.new(glare.outputs["Image"], output.inputs["Image"])
    scene.compositing_node_group = tree


# Matte clay and wire colour by material role, scene-linear.
CLAY = {
    "leaf": ((0.72, 0.62, 0.48), (0.006, 0.070, 0.048)),
    "bg_leaf": ((0.64, 0.58, 0.49), (0.080, 0.160, 0.130)),
    "water": ((0.10, 0.30, 0.36), (0.050, 0.850, 1.000)),
    "bark": ((0.58, 0.50, 0.43), (0.120, 0.062, 0.030)),
    "overlay": ((0.66, 0.60, 0.50), (0.300, 0.110, 0.020)),
}
HIDDEN = {
    "scene": {"mist_volume", "bokeh_mote", "weather"},
    "materials": {"mist_volume", "bokeh_mote", "weather", "bg_leaf"},
    "film": set(),
}


def _clay(role, wired=True):
    from worlds.votive_dew.materials.shaders import material

    body, wire = CLAY[role]
    mat, g = material(f"Clay_{role}")
    line = g.add("Wireframe", {"Size": 0.6}, use_pixel_size=True)
    line = line if wired else g.add("Value")
    matte = g.add("BsdfPrincipled", {"Base Color": body, "Roughness": 0.9, "Specular IOR Level": 0.2})
    ink = g.add("Emission", {"Color": wire})
    g.surface(g.add("MixShader", {0: g.math("MULTIPLY", line, 0.9), 1: matte, 2: ink}))
    mat.cycles.emission_sampling = "NONE"
    return mat


def _cage_material(role):
    from worlds.votive_dew.materials.shaders import material

    mat, g = material(f"Clay_{role}_cage")
    line = g.add("Wireframe", {"Size": 0.9}, use_pixel_size=True)
    ink = g.add("Emission", {"Color": CLAY[role][1], "Strength": 1.3})
    g.surface(g.add("MixShader", {0: line, 1: g.add("BsdfTransparent"), 2: ink}))
    mat.cycles.emission_sampling = "NONE"
    return mat


def _cage(ctx, source, role, shape, step, lift):
    """Wire every nth ring and side of a mesh, on a shell just above it.

    Hero topology is finer than a pixel at delivery size, so its complete
    wireframe is a solid blot. The surface underneath keeps the true shape.
    """
    import numpy as np

    from worlds.votive_dew.geometry.leaf import _mesh, _move, _ring_faces

    rings, sides = shape
    rows, columns = np.arange(step[0] // 2, rings, step[0]), np.arange(0, sides, step[1])
    grid = 1 + rows[:, None] * sides + columns
    shell = np.r_[0, grid.ravel(), rings * sides + 1]
    # Micro dew is one mesh of many identical shells laid end to end.
    count = len(source.data.vertices) // (rings * sides + 2)
    index = (shell + np.arange(count)[:, None] * (rings * sides + 2)).ravel()
    faces = [tuple(v + k * len(shell) for v in f) for k in range(count) for f in _ring_faces(*grid.shape)]

    def posed():
        mesh = source.data
        co, normal = np.empty((2, 3 * len(mesh.vertices)), np.float32)
        mesh.vertices.foreach_get("co", co)
        mesh.vertex_normals.foreach_get("vector", normal)
        return (co + lift * normal).reshape(-1, 3)[index]

    cage = _mesh(f"Cage_{source.name}", "cage", posed(), faces, ctx.collection)
    cage.data.materials.append(_cage_material(role))
    cage.visible_shadow = False

    def follow(_ctx, _frame):
        _move(cage, posed())
        cage.hide_render = source.hide_render

    ctx.on_frame.append(follow)


def _scene(ctx, rig):
    from worlds.votive_dew.edits import RINGS, SIDES
    from worlds.votive_dew.geometry.droplet import HERO, MICRO, MICRO_RINGS, MICRO_SIDES, RESOLUTION

    for role in CLAY:
        ctx.paint(role, _clay(role, wired=role not in ("leaf", "water")))
    _cage(ctx, ctx.leaf, "leaf", (RINGS, SIDES), (2, 4), 0.012)
    for name, shape in RESOLUTION.items():
        step, lift = ((3, 4), 0.012) if name == HERO else ((4, 4), 0.003)
        _cage(ctx, ctx.water[name], "water", shape, step, lift)
    _cage(ctx, ctx.water[MICRO], "water", (MICRO_RINGS, MICRO_SIDES), (4, 4), 0.004)
    rig.clay_rig(ctx)
    ctx.scene.camera.data.dof.use_dof = False
    ctx.scene.view_settings.look = GRADE


def _materials(ctx, rig):
    rig.studio_rig(ctx)
    ctx.scene.view_settings.look = GRADE


def _film(ctx, rig):
    # Four lamps need no light tree, and one scatter event carries thin mist.
    cycles = ctx.scene.cycles
    cycles.use_light_tree, cycles.volume_bounces = False, 1
    cycles.adaptive_threshold, cycles.denoising_use_gpu = 0.03, True
    rig.film_rig(ctx, ctx.look)
    ctx.scene.view_settings.look = ctx.look.grade
    ctx.scene.view_settings.exposure = ctx.look.exposure
    attach_bloom(ctx.scene, ctx.look.bloom, threshold=0.9)


def apply_stage(ctx, stage):
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}. Choose from {STAGES}")
    from worlds.votive_dew.lighting import rig

    hide_roles(ctx, HIDDEN[stage])
    {"scene": _scene, "materials": _materials, "film": _film}[stage](ctx, rig)
