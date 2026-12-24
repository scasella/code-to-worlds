"""Three light rigs. Only the film rig is art-directed, through `FilmLook`.

The bowl is shot like a museum piece: a broad skylight overhead, a warm strip
behind it to draw every edge, and a graded wall for glaze and glass to carry.
Lengths are in Blender units, 10 per metre.
"""

from dataclasses import dataclass
from math import atan2, cos, pi, radians, sin

import bpy
from mathutils import Vector

from ..materials.graph import Graph, material

SUBJECT = Vector((1.0, 0.0, 0.4))


@dataclass(frozen=True)
class FilmLook:
    """Everything an edit may say about light and air."""

    # Gallery skylight, high and slightly behind. The main soft source.
    sky_color: tuple = (0.80, 0.90, 1.0)
    sky: float = 2.6
    sky_size: tuple = (9.0, 5.0)  # a larger panel gives the same light but a dimmer reflection
    # Raking strip behind camera right. It draws edges and glints off the slab.
    rim_color: tuple = (1.0, 0.70, 0.42)
    rim: float = 5.0
    rim_size: tuple = (2.0, 6.0)
    # Cool strip behind camera left, so both sides of a shard have an outline.
    kicker_color: tuple = (0.62, 0.80, 1.0)
    kicker: float = 1.6
    # Large silk on the lens side. Keeps the near wall of the bowl readable.
    fill_color: tuple = (1.0, 0.93, 0.84)
    fill: float = 0.9
    # Bright field behind the slab that only refracted rays can see, so glass
    # stays luminous against a dark wall. Radiance, not irradiance.
    scrim_color: tuple = (0.86, 0.94, 1.0)
    scrim: float = 0.0
    # Hard light through a high window. Off unless an edit opens the blind.
    sun_color: tuple = (1.0, 0.86, 0.66)
    sun: float = 0.0
    sun_azimuth: float = -42.0  # degrees from +Y towards +X
    sun_elevation: float = 38.0
    sun_angle: float = 0.6
    prism: float = 0.0  # degrees between neighbouring primaries of the sun
    lancets: bool = False  # shape the sun with the tall lights of a church window
    penumbra: float = 0.75  # how far the edge of each light melts into its mullion
    shade: float = 0.08  # sunlight left in the middle of a mullion's shadow
    shafts: float = 0.0  # how strongly dusty air shows that light behind the slab
    # Wall behind the slab: a pool of light that falls off into `wall`.
    wall: tuple = (0.0045, 0.0055, 0.0070)
    glow: tuple = (0.070, 0.085, 0.095)
    glow_at: tuple = (2.0, 0.4)  # x and z on the wall
    glow_size: tuple = (9.0, 4.2)
    ambient: tuple = (0.020, 0.024, 0.030)
    exposure: float = 0.0
    grade: str = "AgX - Medium High Contrast"
    bloom: float = 0.22
    shutter: float = 0.14  # of a frame. Short, so film and wireframe register.


def towards(azimuth, elevation):
    a, e = radians(azimuth), radians(elevation)
    return Vector((sin(a) * cos(e), cos(a) * cos(e), sin(e)))


def _lamp(ctx, name, data, location, aim):
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = (Vector(location) - Vector(aim)).to_track_quat("Z", "Y").to_euler()
    ctx.collection.objects.link(obj)
    return obj


def sun(ctx, name, color, energy, azimuth, elevation, angle=1.0):
    data = bpy.data.lights.new(name, "SUN")
    data.color, data.energy, data.angle = color, energy, radians(angle)
    return _lamp(ctx, name, data, SUBJECT + 20 * towards(azimuth, elevation), SUBJECT)


def softbox(ctx, name, color, irradiance, location, size, aim=SUBJECT):
    data = bpy.data.lights.new(name, "AREA")
    data.shape, data.color = "RECTANGLE", color
    data.size, data.size_y = size
    # A Lambertian panel of power P gives E = P / (pi d^2) on its axis.
    data.energy = irradiance * pi * (Vector(location) - Vector(aim)).length_squared
    lamp = _lamp(ctx, name, data, location, aim)
    lamp.visible_camera = lamp.visible_volume_scatter = False
    return lamp


def window(ctx, look, distance=17.0, aim=(0.75, 0.0, 0.4)):
    """Sun through tall leaning lights, drawn in the lamp's own shader.

    Nothing stands in the room to block the other lamps. Edges are smooth ramps
    on the lamp, so the bars melt while the panes of the bowl still cast sharp
    colour. Heads and sills fall outside the pool of light, so it has no outline.
    """
    data = bpy.data.lights.new("Lancet_Sun", "SPOT")
    data.color, data.shadow_soft_size = look.sun_color, 0.07
    data.spot_size, data.spot_blend = radians(44), 0.0
    data.energy = look.sun * 4 * pi * pi * distance**2
    path = towards(look.sun_azimuth, look.sun_elevation)
    lamp = _lamp(ctx, "Lancet_Sun", data, Vector(aim) + distance * path, aim)
    if data.node_tree is None:
        data.use_nodes = True
    g = Graph(data.node_tree, "ShaderNodeOutputLight")
    ray = g.add("NewGeometry", out="Incoming")
    turn = lamp.rotation_euler.to_matrix()
    across, along, depth = (
        g.add("VectorMath", {0: ray, 1: tuple(turn.col[i])}, operation="DOT_PRODUCT", out="Value")
        for i in range(3)
    )
    # The ratio is the same whichever way the ray is counted.
    u, v = (g.times(g.math("DIVIDE", x, depth), distance) for x in (across, along))
    # Bars upright in the window would lie level across the frame, because the
    # lens sits low. Leaning them runs their shadows down it, as the shafts do.
    lean, pitch, bar = radians(-51.0), 3.8, 0.45
    w = g.math("MULTIPLY_ADD", u, cos(lean), g.times(v, sin(lean)))
    from_bar = g.math("SUBTRACT", pitch / 2, g.math("PINGPONG", g.math("SUBTRACT", w, 0.1), pitch / 2))
    light = g.span(from_bar, bar / 2, bar / 2 + look.penumbra, look.shade, 1.0)
    r = g.math("SQRT", g.math("MULTIPLY_ADD", u, u, g.times(v, v)))
    light = g.times(light, g.span(r, 6.6, 2.2))  # gone before the cone of the lamp ends
    g.surface(g.add("Emission", {"Strength": light}))
    return lamp


def _world(ctx, build):
    world = bpy.data.worlds.new("Celadon_World")
    if world.node_tree is None:
        world.use_nodes = True
    g = Graph(world.node_tree, "ShaderNodeOutputWorld")
    g.surface(g.add("Background", {"Color": build(g, g.add("TexCoord", out="Generated"))}))
    ctx.scene.world = world


def _wall(look):
    """Self-lit, so the grade behind the glass is exact and free of noise."""
    mat, g = material("Gallery_Wall")
    x, _, z = g.xyz(g.add("NewGeometry", out="Position"))
    u = g.math("DIVIDE", g.math("SUBTRACT", x, look.glow_at[0]), look.glow_size[0])
    v = g.math("DIVIDE", g.math("SUBTRACT", z, look.glow_at[1]), look.glow_size[1])
    r2 = g.math("MULTIPLY_ADD", u, u, g.times(v, v))
    light = g.shift(look.wall, g.gain(look.glow, g.math("EXPONENT", g.times(r2, -1.0))))
    if look.shafts:
        # Three beams at the slope the sun makes on screen. Drawn, not sampled:
        # a real volume here costs five times the render and leaves speckle.
        slope = atan2(
            sin(radians(look.sun_elevation)),
            cos(radians(look.sun_elevation)) * abs(sin(radians(look.sun_azimuth))),
        )
        across = g.math("MULTIPLY_ADD", x, sin(slope), g.times(z, cos(slope)))
        beam = g.math("PINGPONG", g.math("ADD", across, 0.2), 1.5)
        beam = g.times(g.span(beam, 1.25, 0.35), g.span(across, -4.6, -3.4), g.span(across, 5.2, 4.0))
        dust = g.noise(g.pack(g.times(across, 1.5), g.times(z, 0.12)), 1.0, 4.0, 0.6)
        beam = g.times(beam, g.span(dust, 0.25, 0.75, 0.55, 1.0), look.shafts)
        light = g.shift(light, g.gain(look.sun_color, beam))
    g.surface(g.add("Emission", {"Color": light}))
    mat.cycles.emission_sampling = "NONE"
    return mat


def film_rig(ctx, look, mirrored=True):
    """Unless `mirrored`, water does not show the skylight. Looking straight
    down, its reflection would be a white panel across the evidence."""
    skylight = softbox(ctx, "Skylight", look.sky_color, look.sky, (0.5, 2.5, 9.0), look.sky_size)
    skylight.visible_glossy = mirrored
    # The strips stand wide enough that wet stone never mirrors them into frame.
    softbox(ctx, "Rim_Strip", look.rim_color, look.rim, (11.0, 8.5, 4.8), look.rim_size)
    softbox(ctx, "Kicker_Strip", look.kicker_color, look.kicker, (-9.5, 8.0, 4.4), (1.8, 6.0))
    softbox(ctx, "Lens_Silk", look.fill_color, look.fill, (-5.5, -9.0, 6.5), (6.0, 4.0))
    if look.scrim:
        size = (17.0, 7.0)
        scrim = softbox(ctx, "Scrim", look.scrim_color, 1.0, (2.0, 14.0, 3.6), size, aim=(2.0, 0.0, 0.6))
        scrim.data.energy = look.scrim * pi * size[0] * size[1]
        scrim.visible_diffuse = scrim.visible_glossy = False
    if look.sun:
        path = (look.sun_azimuth, look.sun_elevation)
        if look.lancets:
            window(ctx, look)
        elif look.prism:
            # One sun per primary, a few degrees apart. They add to
            # white on bare stone and part company wherever glass casts an edge.
            for i, name in enumerate(("Red", "Green", "Blue")):
                color = tuple(c * (k == i) for k, c in enumerate(look.sun_color))
                offset = look.prism * (i - 1)
                # A lower sun lights level stone less. Even them out, or white drifts.
                even = sin(radians(path[1])) / sin(radians(path[1] - offset))
                sun(
                    ctx,
                    f"Sun_{name}",
                    color,
                    look.sun * even,
                    path[0] + offset,
                    path[1] - offset,
                    look.sun_angle,
                )
        else:
            sun(ctx, "Window_Sun", look.sun_color, look.sun, *path, look.sun_angle)
    ctx.paint("backdrop", _wall(look))

    def room(g, direction):
        _, _, up = g.xyz(direction)
        return g.mix(g.span(up, -0.2, 0.9), g.gain(look.ambient, 0.35), look.ambient)

    _world(ctx, room)


def studio_rig(ctx):
    """Charcoal sweep with neutral panels, for reading the shaders alone."""
    softbox(ctx, "Studio_Top", (1.0, 0.98, 0.95), 2.6, (0.0, 1.0, 8.5), (7.0, 4.0))
    softbox(ctx, "Studio_Strip_R", (1.0, 0.97, 0.92), 5.0, (7.0, 5.5, 3.5), (1.2, 6.0))
    softbox(ctx, "Studio_Strip_L", (0.90, 0.95, 1.0), 3.4, (-6.0, 4.0, 3.5), (1.0, 6.0))
    softbox(ctx, "Studio_Key", (1.0, 0.98, 0.95), 1.6, (-4.5, -9.5, 6.0), (4.0, 4.0))

    def sweep(g, direction):
        spot = g.lobe(direction, towards(4, -4), 26.0)
        return g.mix(spot, (0.0055, 0.0058, 0.0064), (0.055, 0.057, 0.062))

    _world(ctx, sweep)


def clay_rig(ctx):
    """Bright, even and neutral. Shadows stay soft enough to read topology."""
    sun(ctx, "Clay_Key", (1.0, 0.985, 0.96), 2.2, 214.0, 48.0, 14.0)
    sun(ctx, "Clay_Rim", (0.92, 0.96, 1.0), 1.1, 48.0, 34.0, 20.0)

    def cove(g, direction):
        _, _, up = g.xyz(direction)
        return g.gain(g.mix(g.span(up, -0.20, 0.30), (0.60, 0.655, 0.71), (0.80, 0.86, 0.92)), 0.62)

    _world(ctx, cove)
