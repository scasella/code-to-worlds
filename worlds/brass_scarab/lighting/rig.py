"""Three light rigs. Only the film rig is art-directed, through `FilmLook`.

The beetle is lit like a specimen on a forest floor: a shaft of sun from behind
the lens's left shoulder, one long skylight that rolls over each vault, and a
crisp light from behind that cuts horn and spurs out of the dark. The lamps
stand still and the beetle walks through them. Lengths are in Blender units.
"""

from dataclasses import dataclass
from math import cos, pi, radians, sin

import bpy
from mathutils import Vector

from engine.shader_graph import Graph, material

SUBJECT = Vector((2.2, 0.0, 1.4))  # the middle of the walk


@dataclass(frozen=True)
class FilmLook:
    """Everything an edit may say about light and air."""

    # Skylight through the canopy: long, overhead, a little behind.
    sky_color: tuple = (0.78, 0.92, 1.0)
    sky: float = 2.4
    # The sunbeam. Azimuths run from +Y, which is behind the beetle, towards +X.
    key_color: tuple = (1.0, 0.80, 0.52)
    key: float = 3.6
    key_azimuth: float = -128.0
    key_elevation: float = 42.0
    key_angle: float = 5.0
    # Behind, camera right. It draws the horn, the crests and every spur.
    rim_color: tuple = (0.86, 0.95, 1.0)
    rim: float = 6.0
    rim_azimuth: float = 38.0
    rim_elevation: float = 24.0
    rim_angle: float = 3.0
    # Tall strip behind, camera left, for the tail and the hind legs.
    kicker_color: tuple = (0.60, 0.86, 0.72)
    kicker: float = 2.2
    # Large silk on the lens side. The near flank may not fall to black.
    fill_color: tuple = (0.90, 0.96, 1.0)
    fill: float = 0.7
    # What metal and water see where there is no lamp, as radiance.
    zenith: tuple = (0.030, 0.045, 0.045)
    horizon: tuple = (0.085, 0.130, 0.105)
    ground: tuple = (0.006, 0.008, 0.007)
    # Mist between the beetle and the far ledges, and the beams that show in it.
    mist: tuple = (0.040, 0.070, 0.057)
    mist_top: float = 7.0
    beam_color: tuple = (1.0, 0.84, 0.55)
    beams: float = 0.10
    exposure: float = 0.0
    grade: str = "AgX - Medium High Contrast"
    bloom: float = 0.20
    shutter: float = 0.16  # of a frame. Short, so film and wireframe register.


def towards(azimuth, elevation):
    a, e = radians(azimuth), radians(elevation)
    return Vector((sin(a) * cos(e), cos(a) * cos(e), sin(e)))


def _lamp(ctx, name, data, location, aim=SUBJECT):
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = (Vector(location) - Vector(aim)).to_track_quat("Z", "Y").to_euler()
    ctx.collection.objects.link(obj)
    return obj


def sun(ctx, name, color, energy, azimuth, elevation, angle):
    data = bpy.data.lights.new(name, "SUN")
    data.color, data.energy, data.angle = color, energy, radians(angle)
    return _lamp(ctx, name, data, SUBJECT + 40 * towards(azimuth, elevation))


def softbox(ctx, name, color, irradiance, location, size):
    data = bpy.data.lights.new(name, "AREA")
    data.shape, data.color = "RECTANGLE", color
    data.size, data.size_y = size
    # A Lambertian panel of power P gives E = P / (pi d^2) on its axis.
    data.energy = irradiance * pi * (Vector(location) - SUBJECT).length_squared
    lamp = _lamp(ctx, name, data, location)
    lamp.visible_camera = False
    return lamp


def _world(ctx, build):
    world = bpy.data.worlds.new("Scarab_World")
    if world.node_tree is None:
        world.use_nodes = True
    g = Graph(world.node_tree, "ShaderNodeOutputWorld")
    g.surface(g.add("Background", {"Color": build(g, g.add("TexCoord", out="Generated"))}))
    ctx.scene.world = world


def _air(ctx, look, y, mist, beams):
    """Mist and sunbeams on one upright sheet across the scene at `y`.

    Drawn, not sampled: a real volume costs five times the render and leaves
    speckle. The lens alone sees it, and focus melts what detail it has.
    """
    mat, g = material(f"Forest_Air_{y:.0f}")
    x, _, z = g.xyz(g.add("NewGeometry", out="Position"))
    wisp = g.noise(g.pack(g.times(x, 0.10), g.times(z, 0.34), y), 1.0, 3.0, 0.55, 0.6)
    bank = g.times(
        g.span(z, 0.0, 1.8), g.span(z, look.mist_top * 1.9, 0.8), g.span(wisp, 0.25, 0.75, 0.45, 1.25)
    )
    # Shafts lean the way the sunlight falls and fade before they reach the ground.
    across = g.math("MULTIPLY_ADD", x, 0.82, g.times(z, 0.57))
    comb = g.noise(g.pack(g.times(across, 0.42), y), 1.0, 2.0, 0.6)
    shaft = g.times(g.span(comb, 0.44, 0.70), g.span(across, -13.0, -4.0), g.span(across, 17.0, 5.0))
    shaft = g.times(shaft, g.span(z, 0.2, 5.0), beams)
    light = g.shift(g.gain(look.mist, g.times(bank, mist)), g.gain(look.beam_color, shaft))
    clear = g.add("BsdfTransparent")
    g.surface(g.sum(clear, g.add("Emission", {"Color": light})))
    mat.cycles.emission_sampling = "NONE"
    mesh = bpy.data.meshes.new(mat.name)
    mesh.from_pydata([(-45, y, 0), (55, y, 0), (55, y, 30), (-45, y, 30)], [], [(0, 1, 2, 3)])
    mesh.materials.append(mat)
    sheet = bpy.data.objects.new(mat.name, mesh)
    ctx.collection.objects.link(sheet)
    for ray in ("diffuse", "glossy", "transmission", "volume_scatter", "shadow"):
        setattr(sheet, f"visible_{ray}", False)


def film_rig(ctx, look):
    # The skylight starts behind the track, so a lens looking straight down
    # never finds it lying as a white panel in the wet slate.
    softbox(ctx, "Canopy", look.sky_color, look.sky, (2.0, 10.5, 14.0), (26.0, 9.0))
    sun(ctx, "Sunbeam", look.key_color, look.key, look.key_azimuth, look.key_elevation, look.key_angle)
    sun(ctx, "Rim", look.rim_color, look.rim, look.rim_azimuth, look.rim_elevation, look.rim_angle)
    softbox(
        ctx, "Kicker", look.kicker_color, look.kicker, (-13.0, 11.0, 13.5), (5.0, 7.0)
    )  # too high for the wet slate to mirror
    softbox(ctx, "Lens_Silk", look.fill_color, look.fill, (-8.0, -29.0, 17.0), (17.0, 10.0))
    # One veil before the ledges and a brighter one among them, so the near row
    # stands dark against the far one.
    _air(ctx, look, 12.0, mist=0.55, beams=look.beams)
    _air(ctx, look, 24.0, mist=1.6, beams=0.6 * look.beams)

    def forest(g, direction):
        _, _, up = g.xyz(direction)
        above = g.mix(g.span(up, 0.02, 0.75), look.horizon, look.zenith)
        return g.mix(g.span(up, -0.12, 0.03), look.ground, above)

    _world(ctx, forest)


def studio_rig(ctx):
    """Charcoal sweep with neutral panels, for reading the shaders alone."""
    softbox(ctx, "Studio_Top", (1.0, 0.98, 0.95), 2.8, (2.0, 7.0, 15.0), (22.0, 7.0))
    softbox(ctx, "Studio_Strip_R", (1.0, 0.97, 0.92), 4.2, (19.0, 11.0, 7.0), (3.0, 14.0))
    softbox(ctx, "Studio_Strip_L", (0.90, 0.95, 1.0), 3.2, (-13.0, 9.0, 13.0), (3.0, 8.0))
    softbox(ctx, "Studio_Key", (1.0, 0.98, 0.95), 1.9, (-6.0, -18.0, 12.0), (10.0, 8.0))

    def sweep(g, direction):
        _, _, up = g.xyz(direction)
        return g.mix(g.span(up, -0.1, 0.6), (0.010, 0.0105, 0.0115), (0.045, 0.046, 0.050))

    _world(ctx, sweep)


def clay_rig(ctx):
    """Bright, even and neutral. Shadows stay soft enough to read topology."""
    sun(ctx, "Clay_Key", (1.0, 0.97, 0.92), 2.6, -142.0, 48.0, 12.0)
    sun(ctx, "Clay_Rim", (0.90, 0.95, 1.0), 1.5, 42.0, 34.0, 18.0)

    def cove(g, direction):
        _, _, up = g.xyz(direction)
        return g.mix(g.span(up, -0.20, 0.35), (0.20, 0.215, 0.235), (0.36, 0.385, 0.41))

    _world(ctx, cove)
