"""Three light rigs. Only the film rig is art-directed, through `FilmLook`.

The tank is lit the way wave tanks are photographed: a slatted wall glows
behind the water, one long skylight above and behind draws every crest, the
sun comes over the lens's left shoulder for the buoy, and a small lamp burns
inside the lantern itself. Lengths are in Blender units.
"""

from dataclasses import dataclass
from math import cos, pi, radians, sin

import bpy
from mathutils import Vector

from engine.shader_graph import Graph, material

SUBJECT = Vector((6.2, 0.0, 2.4))  # where the bore meets the buoy


@dataclass(frozen=True)
class FilmLook:
    """Everything an edit may say about light and air. The glowing wall is a material."""

    # Skylight: long, overhead, behind the tank. It lies along every wave crest.
    sky_color: tuple = (0.92, 0.97, 1.0)
    sky: float = 2.6
    # The sun. Azimuths run from +Y, which is behind the tank, towards +X.
    key_color: tuple = (1.0, 0.86, 0.66)
    key: float = 3.0
    key_azimuth: float = -136.0
    key_elevation: float = 40.0
    key_angle: float = 7.0
    # Behind, camera right. It edges the lantern, the sheer and the crest.
    rim_color: tuple = (1.0, 0.95, 0.86)
    rim: float = 3.2
    rim_azimuth: float = 36.0
    rim_elevation: float = 34.0
    rim_angle: float = 8.0
    # Tall strip behind, camera left, for the gate and the posts.
    kicker_color: tuple = (0.80, 0.93, 1.0)
    kicker: float = 1.4
    # Large silk on the lens side. The near strakes may not fall to black.
    fill_color: tuple = (1.0, 0.97, 0.92)
    fill: float = 0.9
    # The lamp inside the lantern, in watts at this scale.
    lamp_color: tuple = (1.0, 0.60, 0.26)
    lamp: float = 1.4
    # What metal and water see where there is no lamp, as radiance.
    zenith: tuple = (0.120, 0.140, 0.155)
    horizon: tuple = (0.200, 0.215, 0.215)
    ground: tuple = (0.020, 0.021, 0.022)
    # A tall lit screen in the room behind the lens. The front glass, and above
    # all a metal wall of mercury, can only show what stands there.
    screen: tuple = (0.30, 0.29, 0.27)
    screen_bars: float = 0.0  # share of it cut by upright bars, as a tall window is
    # Mist between the tank and the wall.
    mist: tuple = (0.0, 0.0, 0.0)
    mist_top: float = 5.0
    exposure: float = 0.0
    grade: str = "AgX - Medium High Contrast"
    bloom: float = 0.16
    shutter: float = 0.18  # of a frame. Short, so film and wireframe register.


def towards(azimuth, elevation):
    a, e = radians(azimuth), radians(elevation)
    return Vector((sin(a) * cos(e), cos(a) * cos(e), sin(e)))


def _lamp(ctx, name, data, location, aim=SUBJECT):
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = (Vector(location) - Vector(aim)).to_track_quat("Z", "Y").to_euler()
    ctx.collection.objects.link(obj)
    # Water may mirror a lamp, but looking through it must show the wall and
    # never the bare panel that hangs in front.
    obj.visible_transmission = False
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


def lantern(ctx, color, watts):
    """A small lamp at the focus of the prisms. It rides with the buoy."""
    if not watts:
        return
    lens = ctx.buoy["Buoy_Lens"]
    data = bpy.data.lights.new("Lantern", "POINT")
    data.color, data.energy, data.shadow_soft_size = color, watts, 0.12
    lamp = bpy.data.objects.new("Lantern", data)
    ctx.collection.objects.link(lamp)
    lamp.parent, lamp.location = lens, (0.0, 0.0, 1.005)
    lamp.visible_camera = lamp.visible_glossy = lamp.visible_transmission = False
    lens.visible_shadow = False


def _world(ctx, build):
    world = bpy.data.worlds.new("Flume_World")
    if world.node_tree is None:
        world.use_nodes = True
    g = Graph(world.node_tree, "ShaderNodeOutputWorld")
    light = build(g, g.add("TexCoord", out="Generated"))
    if ctx.plate:
        # Only the lens sees the dark plate. Brass still mirrors the room, and
        # rays bent by the water still find the light that makes it glow.
        path = g.add("LightPath", out="Is Transmission Ray")
        light = g.gain(light, g.math("MULTIPLY_ADD", path, 0.7, 1.0))
        light = g.mix(path.node.outputs["Is Camera Ray"], light, ctx.plate)
    g.surface(g.add("Background", {"Color": light}))
    ctx.scene.world = world


def _screen(g, direction, base, light, bars=0.0):
    """A lit screen low behind the lens, brightest at the top, with soft ends.

    A flat mirror of mercury shows a plain screen as a plain grey card. Bars and
    a fall of light towards the floor are what make it read as metal.
    """
    across, along, up = g.xyz(direction)
    tall = g.times(g.span(up, -0.34, -0.10), g.span(up, 0.30, 0.02))
    wide = g.times(g.span(across, -0.62, -0.30), g.span(across, 0.40, 0.02))
    if bars:
        slot = g.math("PINGPONG", g.math("MULTIPLY_ADD", across, 9.0, 0.30), 0.5)
        fall = g.span(up, -0.270, -0.110, 0.22, 1.0)
        lit = g.times(g.span(slot, 0.10, 0.22), fall)
        tall = g.times(tall, g.math("MULTIPLY_ADD", lit, bars, 1.0 - bars))
    return g.shift(base, g.gain(light, g.times(tall, wide, g.span(along, -0.30, -0.70))))


def _mist(ctx, look):
    """Cold air pooled behind the tank, on one upright sheet.

    Drawn, not sampled: a real volume costs five times the render and leaves
    speckle. Water in front of it must bend it, so refracted rays see it too.
    """
    if not any(look.mist):
        return
    mat, g = material("Cold_Mist")
    x, _, z = g.xyz(g.add("NewGeometry", out="Position"))
    wisp = g.noise(g.pack(g.times(x, 0.16), g.times(z, 0.42), g.times(g.clock(), 0.9)), 1.0, 4.0, 0.6, 0.8)
    bank = g.times(g.span(z, look.mist_top, 0.2), g.span(wisp, 0.30, 0.72, 0.25, 1.25))
    light = g.add("Emission", {"Color": g.gain(look.mist, bank)})
    g.surface(g.sum(g.add("BsdfTransparent"), light))
    mat.cycles.emission_sampling = "NONE"
    mesh = bpy.data.meshes.new(mat.name)
    mesh.from_pydata([(-25, 5, -6), (35, 5, -6), (35, 5, 12), (-25, 5, 12)], [], [(0, 1, 2, 3)])
    mesh.materials.append(mat)
    sheet = bpy.data.objects.new(mat.name, mesh)
    sheet["material_role"] = "weather"
    ctx.collection.objects.link(sheet)
    for ray in ("diffuse", "glossy", "volume_scatter", "shadow"):
        setattr(sheet, f"visible_{ray}", False)


def film_rig(ctx, look, frozen=False):
    softbox(ctx, "Skylight", look.sky_color, look.sky, (5.2, 6.4, 13.0), (18.0, 4.5))
    sun(ctx, "Sunbeam", look.key_color, look.key, look.key_azimuth, look.key_elevation, look.key_angle)
    sun(ctx, "Rim", look.rim_color, look.rim, look.rim_azimuth, look.rim_elevation, look.rim_angle)
    softbox(ctx, "Kicker", look.kicker_color, look.kicker, (-9.0, 7.0, 6.5), (3.0, 9.0))
    softbox(ctx, "Lens_Silk", look.fill_color, look.fill, (-3.0, -24.0, 13.0), (14.0, 9.0))
    lantern(ctx, look.lamp_color, look.lamp)
    if not frozen:
        _mist(ctx, look)

    def room(g, direction):
        _, _, up = g.xyz(direction)
        above = g.mix(g.span(up, 0.02, 0.80), look.horizon, look.zenith)
        below = g.mix(g.span(up, -0.30, 0.03), look.ground, above)
        # Square to the lens the front pane would lay the screen over the plate as haze.
        screen = [0.25 * c for c in look.screen] if ctx.plate else look.screen
        return _screen(g, direction, below, screen, look.screen_bars)

    _world(ctx, room)


def studio_rig(ctx, look):
    """Charcoal sweep with neutral panels, for reading the shaders alone.

    Clear liquid is only visible against light, so the sweep glows softly
    behind the tank and falls to charcoal at the edge of the frame.
    """
    softbox(ctx, "Studio_Top", (1.0, 0.98, 0.95), 2.6, (5.0, 5.5, 13.0), (16.0, 4.0))
    softbox(ctx, "Studio_Strip_R", (1.0, 0.97, 0.92), 2.4, (18.0, 7.0, 7.0), (3.0, 12.0))
    softbox(ctx, "Studio_Strip_L", (0.90, 0.95, 1.0), 2.0, (-9.0, 7.0, 7.0), (3.0, 10.0))
    softbox(ctx, "Studio_Key", (1.0, 0.98, 0.95), 2.2, (-4.0, -19.0, 14.0), (12.0, 9.0))
    lantern(ctx, look.lamp_color, look.lamp)

    def sweep(g, direction):
        across, along, up = g.xyz(direction)
        base = g.mix(g.span(up, -0.2, 0.7), (0.014, 0.0145, 0.0155), (0.034, 0.035, 0.038))
        dx = g.math("DIVIDE", g.math("ADD", across, 0.13), 0.20)
        dz = g.math("DIVIDE", g.math("ADD", up, 0.205), 0.085)
        away = g.math("MULTIPLY_ADD", dx, dx, g.times(dz, dz))
        halo = g.times(g.math("EXPONENT", g.times(away, -1.0)), g.math("GREATER_THAN", along, 0.0))
        lit = g.shift(base, g.gain((0.46, 0.46, 0.47), halo))
        return _screen(g, direction, lit, (0.30, 0.30, 0.31))

    _world(ctx, sweep)


def clay_rig(ctx):
    """Bright, even and neutral. Shadows stay soft enough to read topology."""
    sun(ctx, "Clay_Key", (1.0, 0.97, 0.92), 2.4, -142.0, 48.0, 12.0)
    sun(ctx, "Clay_Rim", (0.90, 0.95, 1.0), 1.3, 42.0, 44.0, 18.0)

    def cove(g, direction):
        _, _, up = g.xyz(direction)
        return g.mix(g.span(up, -0.20, 0.35), (0.20, 0.215, 0.235), (0.36, 0.385, 0.41))

    _world(ctx, cove)
